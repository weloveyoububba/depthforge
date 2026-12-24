import React, { useCallback, useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { Check, Pause, Play, RotateCcw } from './icons';
import { SaveFileButton } from './SaveFileButton';
import type { Flash } from './useFlash';
import type { StudioScene } from '../types/studio';
import { aiIsFast, estimateFrameDepth, makeRoomForOtherAi, releaseAi } from '../engine/depthEngine';
import { measureScanInBackground, solveHandInBackground, alignOutlinesInBackground } from '../engine/fusionClient';
import { HandRecorder, RATE, withLoad } from '../engine/handRecorder';
import { dropHand, keepHand, keepPart, keptHand, keptPart, noteHand, type KeptHand } from '../engine/handKeep';
import { packHand } from '../engine/handFile';
import { buildHandScan, type HandPicture } from '../engine/handScan';
import { HandCoach, TOO_DARK } from '../engine/handWatch';
import { isOn, type Followed, type Outline, type Tap } from '../engine/itemOutline';
import { CopyLogButton } from './CopyLogButton';
import { doing, jot } from '../engine/journal';
import { aiClosed, Outliner, SpotFollower, forgetHandAiCrash, handAiIsSlow, isIPhone } from '../engine/outlineClient';
import type { Pixels } from '../engine/scanFlow';
import type { Spot } from '../engine/spotTrack';
import type { ScanOutcome } from '../engine/scanSolver';
import type { PhoneSensorTracker } from '../engine/sensorTracker';
import { stayAwake } from '../engine/stayAwake';

export interface HandJob {
  share: number;
  label: string;
  secondsLeft: null;
}

interface HandScannerProps {
  /** The live camera picture, shown by the scanner behind this one */
  videoRef: React.RefObject<HTMLVideoElement | null>;
  sensorRef: React.RefObject<PhoneSensorTracker | null>;
  cameraReady: boolean;
  flash: Flash;
  depthScale: number;
  /** Null when the AI is ready to use, otherwise what is wrong */
  checkAi: () => Promise<string | null>;
  /** Switched off while the item is built, and on again for another try */
  onCamera: (on: boolean) => void;
  /** What the progress card shows; null puts it away */
  onJob: (job: HandJob | null) => void;
  onFinishScan: (scene: StudioScene, photogrammetry: undefined, outcome: ScanOutcome) => void | Promise<void>;
  /** Gets the recording for saving with the result, for testing */
  onKeepScan?: (scan: () => Promise<Blob>) => void;
  /** Back to choosing how to scan */
  onBack: () => void;
}

type Phase = 'aim' | 'check' | 'film' | 'pause' | 'full' | 'build' | 'lost';

/** Tells one choice of pictures from another. The number in front goes up when a step finds something else in the same ones */
const tagOf = (list: HandPicture[]): string => `2 ${list.length} ${list.reduce((s, p) => s + p.time, 0).toFixed(3)}`;

const asFile = (b: Blob): File => new File([b], 'hand-recording.dfscan', { type: b.type });
const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

function paint(p: Pixels, long: number): HTMLCanvasElement {
  const k = Math.min(1, long / Math.max(p.width, p.height));
  const whole = document.createElement('canvas');
  whole.width = p.width;
  whole.height = p.height;
  whole.getContext('2d')!.putImageData(new ImageData(p.data as Uint8ClampedArray<ArrayBuffer>, p.width, p.height), 0, 0);
  if (k === 1) return whole;
  const out = document.createElement('canvas');
  out.width = Math.round(p.width * k);
  out.height = Math.round(p.height * k);
  const pen = out.getContext('2d')!;
  pen.imageSmoothingQuality = 'high';
  pen.drawImage(whole, 0, 0, out.width, out.height);
  whole.width = 0;
  return out;
}

/** Everything but the item, darkened, and a bright line round it */
function drawOutline(o: Outline, w: number, h: number): string {
  const c = document.createElement('canvas');
  const k = Math.min(1, 720 / Math.max(w, h));
  c.width = Math.round(w * k);
  c.height = Math.round(h * k);
  const g = c.getContext('2d')!;
  const px = g.createImageData(c.width, c.height);
  const on = (x: number, y: number) => isOn(o, (x + 0.5) / k, (y + 0.5) / k);
  for (let y = 0; y < c.height; y++)
    for (let x = 0; x < c.width; x++) {
      const i = (y * c.width + x) * 4;
      if (!on(x, y)) px.data.set([4, 6, 10, 165], i);
      else if (!on(x - 2, y) || !on(x + 2, y) || !on(x, y - 2) || !on(x, y + 2)) px.data.set([34, 211, 238, 255], i);
    }
  g.putImageData(px, 0, 0);
  const url = c.toDataURL('image/png');
  c.width = 0;
  return url;
}

/**
 * Scanning an item in the hand: the phone stays where it is, the person taps the item and turns it. Everything on
 * the screen from that tap to the finished pictures, laid over the scanner's camera picture.
 */
export const HandScanner: React.FC<HandScannerProps> = ({
  videoRef,
  sensorRef,
  cameraReady,
  flash,
  depthScale,
  checkAi,
  onCamera,
  onJob,
  onFinishScan,
  onKeepScan,
  onBack,
}) => {
  const [phase, setPhaseState] = useState<Phase>('aim');
  const phaseRef = useRef<Phase>('aim');
  const setPhase = (p: Phase) => {
    phaseRef.current = p;
    setPhaseState(p);
  };
  const [advice, setAdvice] = useState<{ line: string; warn: boolean }>({ line: '', warn: false });
  const [count, setCount] = useState(0);
  const [seconds, setSeconds] = useState(0);
  const [note, setNote] = useState<string | null>(null);
  /** Where the tap was on the screen, to show it was understood */
  const [mark, setMark] = useState<{ x: number; y: number } | null>(null);
  const recorderRef = useRef<HandRecorder>(null as unknown as HandRecorder);
  recorderRef.current ??= new HandRecorder();
  const coachRef = useRef(new HandCoach());
  const tapsRef = useRef<Tap[]>([]);
  const [taps, setTaps] = useState(0);
  /** What the taps so far mean, to tell a tap on the item from one beside it */
  const outlineRef = useRef<Outline | null>(null);
  /** The last recording, to send in when it could not be built */
  const [lost, setLost] = useState<File | 'failed' | null>(null);
  /** What stopped the building, when it was not the pictures */
  const [whyLost, setWhyLost] = useState<string | null>(null);
  const outlinerRef = useRef<Outliner>(null as unknown as Outliner);
  outlinerRef.current ??= new Outliner();
  const followerRef = useRef<SpotFollower | null>(null);
  /** How far the outline AI is with opening; null once it is ready */
  const [opening, setOpening] = useState<string | null>('Getting the outline AI ready');
  /** The graphics chip can't be used here, so everything takes many times as long */
  const [slow, setSlow] = useState<{ problem: string } | null>(null);
  /** The tapped picture, with what will be scanned marked on it */
  const [still, setStill] = useState<{ url: string; box: DOMRect; marked: string | null; busy: boolean } | null>(null);
  /** Moment the recording began, as the clock of performance.now() */
  const beganRef = useRef(0);
  const lastRef = useRef(-1);
  /** Seconds filmed, without the pauses */
  const filmedRef = useRef(0);
  /** Goes up whenever running work should give up */
  const sessionRef = useRef(0);
  /** A recording that was still being built when the page went away */
  const [left, setLeft] = useState<{ kept: KeptHand; file: File | 'failed' | null } | null>(null);

  const takePicture = useCallback(() => {
    const video = videoRef.current;
    if (!video || phaseRef.current !== 'film') return;
    const time = (performance.now() - beganRef.current) / 1000;
    // The camera's pictures come a little early or late, so half of one is let through
    if (lastRef.current >= 0 && time - lastRef.current < 1 / RATE - 0.012) return;
    const sensor = sensorRef.current?.getTelemetry();
    const sensed = sensor && (sensor.hasOrientation || sensor.hasGyro);
    const recorder = recorderRef.current;
    const look = recorder.take(video, time, sensed ? sensor.quaternion.clone() : null);
    if (!look) return;
    if (lastRef.current >= 0) filmedRef.current += Math.min(0.5, time - lastRef.current);
    lastRef.current = time;
    const said = coachRef.current.say(look, sensed ? sensor.angularSpeedDegPerSec : null, time);
    setAdvice((was) => (was.line === said.line ? was : said));
    if (recorder.shots.length % 4 === 1) {
      setCount(recorder.shots.length);
      setSeconds(filmedRef.current);
    }
    if (recorder.filled >= 1) setPhase('full');
  }, [videoRef, sensorRef]);

  // Every new camera picture is offered to the recorder
  useEffect(() => {
    const video = videoRef.current;
    if (!cameraReady || !video) return;
    let over = false;
    let handle = 0;
    const byFrame = 'requestVideoFrameCallback' in video;
    const next = () => {
      if (over) return;
      handle = byFrame ? video.requestVideoFrameCallback(tick) : window.requestAnimationFrame(tick);
    };
    const tick = () => {
      takePicture();
      next();
    };
    next();
    return () => {
      over = true;
      if (byFrame) video.cancelVideoFrameCallback(handle);
      else window.cancelAnimationFrame(handle);
    };
  }, [cameraReady, takePicture, videoRef]);

  // A phone that dims or locks half way would end the recording
  const awake = phase === 'aim' || phase === 'film' || phase === 'build';
  useEffect(() => (awake ? stayAwake() : undefined), [awake]);

  // Another app in front stops the camera, so the recording waits too
  useEffect(() => {
    const hide = () => {
      if (document.visibilityState !== 'visible' && phaseRef.current === 'film') setPhase('pause');
    };
    document.addEventListener('visibilitychange', hide);
    return () => document.removeEventListener('visibilitychange', hide);
  }, []);

  /** The depth AI has run since the page was opened, so it need not be tried before building */
  const depthWorksRef = useRef(false);

  const openOutliner = useCallback(async () => {
    setOpening('Getting the outline AI ready');
    // Two AIs at once are too much for a phone: it closes the whole page
    const session = sessionRef.current;
    depthWorksRef.current ||= await makeRoomForOtherAi();
    aiClosed();
    if (session !== sessionRef.current) return;
    outlinerRef.current.open((share) => setOpening(share < 0.995 ? `Getting the outline AI ready, ${Math.round(share * 100)}%` : 'Starting the outline AI')).then(
      () => {
        setSlow(outlinerRef.current.slow ? { problem: outlinerRef.current.problem } : null);
        setOpening(null);
      },
      (err) => {
        if (session !== sessionRef.current) return;
        console.warn('Outline AI unavailable:', err);
        setOpening("The outline AI couldn't load. Check your connection, then go back and try again");
      }
    );
  }, []);

  /** Another go at the quick way, for when it only failed by chance */
  const tryFast = () => {
    forgetHandAiCrash();
    outlinerRef.current.close();
    void openOutliner();
  };

  // --- a recording left over from before is asked about first, as building it needs all the memory there is
  useEffect(() => {
    let over = false;
    void keptHand().then(async (kept) => {
      if (over) return;
      if (!kept) return void openOutliner();
      setLeft({ kept, file: null });
      try {
        // Not next to the building, which needs the memory
        const file = asFile(await packHand(withLoad(kept.pictures), kept.taps, 'hand', kept.step, () => over || phaseRef.current !== 'aim'));
        if (!over) setLeft((was) => was && { ...was, file });
      } catch (err) {
        if (over || phaseRef.current !== 'aim') return;
        jot(`packing failed: ${String(err)}`);
        setLeft((was) => was && { ...was, file: 'failed' });
      }
    });
    return () => {
      over = true;
      sessionRef.current++;
      recorderRef.current.clear();
      outlinerRef.current.close();
      followerRef.current?.close();
    };
  }, [openOutliner]);

  useEffect(() => {
    const url = still?.url;
    return url ? () => URL.revokeObjectURL(url) : undefined;
  }, [still?.url]);

  const reset = () => {
    sessionRef.current++;
    setStill(null);
    recorderRef.current.clear();
    coachRef.current = new HandCoach();
    tapsRef.current = [];
    setTaps(0);
    outlineRef.current = null;
    lastRef.current = -1;
    filmedRef.current = 0;
    setCount(0);
    setSeconds(0);
    setMark(null);
    setNote(null);
    setPhase('aim');
  };

  /** Marks what the taps so far mean, on the picture they were made in */
  const showOutline = async (blob: Blob, w: number, h: number) => {
    const mine = ++sessionRef.current;
    setStill((was) => was && { ...was, busy: true });
    try {
      const o = await outlinerRef.current.outline(blob, tapsRef.current);
      if (mine !== sessionRef.current) return;
      setNote(o ? null : "Couldn't make out an item there. Tap its middle");
      if (o) outlineRef.current = o;
      else tapsRef.current.pop();
      setTaps(tapsRef.current.length);
      setStill((was) => was && { ...was, busy: false, marked: o ? drawOutline(o, w, h) : was.marked });
    } catch (err) {
      if (mine !== sessionRef.current) return;
      console.warn('Outline failed:', err);
      reset();
      setNote('That did not work. Tap your item again');
      outlinerRef.current.close();
      void openOutliner();
    }
  };

  const handleTap = async (e: React.MouseEvent<HTMLElement>) => {
    const video = videoRef.current;
    if (!video || (phase === 'aim' ? video.readyState < 2 || opening !== null : phase !== 'check' || !still || still.busy)) return;
    const box = still?.box ?? video.getBoundingClientRect();
    // The picture fills the box and is cropped evenly, like object-fit: cover
    const fit = Math.max(box.width / video.videoWidth, box.height / video.videoHeight);
    const along = (at: number, from: number, size: number, full: number) =>
      Math.max(0, Math.min(1, ((at - from - size / 2) / fit + full / 2) / full));
    const tap = {
      x: along(e.clientX, box.left, box.width, video.videoWidth),
      y: along(e.clientY, box.top, box.height, video.videoHeight),
    };
    setMark({ x: e.clientX, y: e.clientY });
    const recorder = recorderRef.current;
    if (phase === 'aim') {
      recorder.watch.start(tap);
      beganRef.current = performance.now();
      // The very picture that was tapped comes first, as the tapped point belongs to it
      const sensor = sensorRef.current?.getTelemetry();
      if (!recorder.take(video, 0, sensor && (sensor.hasOrientation || sensor.hasGyro) ? sensor.quaternion.clone() : null)) return;
      tapsRef.current = [tap];
      setPhase('check');
      setStill({ url: '', box, marked: null, busy: true });
      const [first] = await recorder.pictures();
      if (phaseRef.current !== 'check' || !first) return;
      setStill({ url: URL.createObjectURL(first.blob), box, marked: null, busy: true });
      void showOutline(first.blob, first.width, first.height);
      return;
    }
    const first = recorder.shots[0];
    if (!first?.blob) return;
    // A dark part belongs to it as well; a bright one doesn't
    const off = outlineRef.current !== null && isOn(outlineRef.current, tap.x * first.width, tap.y * first.height);
    tapsRef.current = [...tapsRef.current, { ...tap, off }];
    void showOutline(first.blob, first.width, first.height);
  };

  const undoTap = () => {
    const first = recorderRef.current.shots[0];
    if (!first?.blob || tapsRef.current.length < 2 || still?.busy) return;
    tapsRef.current = tapsRef.current.slice(0, -1);
    setMark(null);
    void showOutline(first.blob, first.width, first.height);
  };

  const begin = () => {
    setStill(null);
    setMark(null);
    setNote(null);
    // The clock goes on from the tapped picture, so the gap shows
    lastRef.current = -1;
    setAdvice({ line: 'Turn it slowly, all the way round', warn: false });
    setPhase('film');
  };

  /** Builds what was just filmed, or a recording that was left over from before */
  const finish = async (again: KeptHand | null = null) => {
    const mine = ++sessionRef.current;
    const stopped = () => mine !== sessionRef.current;
    const recorder = recorderRef.current;
    setPhase('build');
    setNote(null);
    onJob({ share: 0, label: 'Checking the AI', secondsLeft: null });
    // Known to work: opening it now would put two AIs side by side
    depthWorksRef.current ||= await makeRoomForOtherAi();
    if (!depthWorksRef.current) outlinerRef.current.close();
    const problem = depthWorksRef.current ? null : await checkAi();
    if (stopped()) return;
    if (problem) {
      // Never waste a good recording: hold on to it until the AI is there
      onJob(null);
      if (again) {
        setPhase('aim');
        setNote(`The AI isn't available (${problem})`);
        return;
      }
      setNote(`Your pictures are safe. The AI isn't available (${problem}). Tap Finish to try again.`);
      setPhase('pause');
      return;
    }
    // Known to work; it is opened again when its turn comes, as two AIs at once are too much for some phones
    releaseAi();
    aiClosed();
    onCamera(false);
    jot(`building, ${again ? `again, it stopped at step ${again.step}` : `${recorder.shots.length} pictures`}`);
    onJob({ share: 0, label: 'Getting ready', secondsLeft: null });
    const kept: string[] = [];
    let pack: (() => Promise<Blob>) | null = null;
    setLost(null);
    setWhyLost(null);
    let problemMet: string | null = null;
    const marks = [0, 0.22, 0.42, 0.66, 0.77];
    const spans = [0.22, 0.2, 0.24, 0.11, 0.16];
    try {
      const pictures: HandPicture[] = again ? withLoad(again.pictures) : await recorder.pictures();
      const taps = again ? again.taps : tapsRef.current;
      const tries = (again?.tries ?? 0) + 1;
      pack = () => packHand(pictures, taps, 'hand', again?.step);
      onKeepScan?.(pack);
      // Stored already when it is a second try
      if (again) await noteHand(0, tries, pictures.length);
      else await keepHand(pictures, taps, tries);
      if (stopped()) return;
      let at = 0;
      const began: number[] = [];
      const slowly: string[] = aiIsFast() ? [] : ['depth'];
      const made = await buildHandScan(
        { pictures, taps },
        {
          // Where the phone gave up before, it is spared the second time
          fast: aiIsFast(),
          fastHand: !handAiIsSlow() && !outlinerRef.current.slow,
          stopped,
          ai: async (p, rgb, gw, gh) => {
            const small = paint(p, 518);
            const url = small.toDataURL('image/jpeg', 0.92);
            small.width = 0;
            const r = await estimateFrameDepth(url, rgb, gw, gh, 'auto', undefined, true);
            return r.source === 'ai' ? r.depth : null;
          },
          measure: measureScanInBackground,
          follow: async (list, taps, onStep) => {
            const before = await keptPart<Followed>('outlines', tagOf(list));
            if (before) {
              jot('step 1 was done already');
              return before;
            }
            const got = await outlinerRef.current.follow(list.map((p) => p.blob), taps, onStep);
            if (outlinerRef.current.slow) slowly.push('outline');
            // Its memory is needed for the 3D work
            outlinerRef.current.close();
            if (got && !stopped()) await keepPart('outlines', tagOf(list), got);
            return got;
          },
          spots: async (list, outlines, onStep) => {
            const before = await keptPart<Spot[]>('spots', tagOf(list));
            if (before) {
              jot('step 2 was done already');
              return { spots: before };
            }
            // If this step took the page down before, it is done in a gentler way: first with one AI instead of two, then with none,
            // when the details in the pictures have to do
            const tried = (await keptPart<number>('spots tried', tagOf(list))) ?? 0;
            if (again?.step === 2 && tried > 1) {
              jot('step 2 left out, it was too much for this phone');
              return { spots: [] };
            }
            if (handAiIsSlow()) await keepPart('spots tried', tagOf(list), tried + 1);
            const follower = new SpotFollower();
            followerRef.current = follower;
            try {
              const spots = await follower.follow(list.map((p) => p.blob), list.map((p) => ({ width: p.width, height: p.height })), outlines, !tried, onStep);
              if (follower.slow) slowly.push('spots');
              if (!stopped()) await keepPart('spots', tagOf(list), spots);
              // Without a graphics chip every look takes some ten seconds, so there can't be too many
              let looks = follower.slow ? 12 : Infinity;
              return { spots, across: async (moments) => (looks-- > 0 ? follower.across(moments) : null), done: () => follower.close() };
            } catch (err) {
              // The details in the pictures may still be enough
              console.warn('Following spots failed:', err);
              jot(`step 2 went without the tracking AI: ${String(err)}`);
              follower.close();
              return { spots: [] };
            }
          },
          solve: solveHandInBackground,
          align: alignOutlinesInBackground,
          keep: async (p) => {
            const c = paint(p, 2048);
            const blob = await new Promise<Blob | null>((done) => c.toBlob(done, 'image/jpeg', 0.9));
            c.width = 0;
            if (!blob) throw new Error('The phone could not store a picture');
            kept.push(URL.createObjectURL(blob));
            return kept[kept.length - 1];
          },
          rest: releaseAi,
          onStep: (step, label, share) => {
            if (stopped()) return;
            if (step !== at) {
              began.push(performance.now());
              void noteHand((at = step), tries, pictures.length);
              jot(`step ${step}`);
            }
            doing(`step ${step}, ${label}`);
            onJob({ share: marks[step - 1] + spans[step - 1] * share, label, secondsLeft: null });
          },
        },
        depthScale
      );
      if (stopped()) return;
      if (made && made.frames.length) {
        const used = new Set(made.frames.map((f) => f.hdTextureUrl));
        for (const url of kept.splice(0)) if (!used.has(url)) URL.revokeObjectURL(url);
        recorder.clear();
        releaseAi();
        onJob({ share: 0.93, label: 'Building your item', secondsLeft: null });
        const took = began.map((t, i) => Math.round(((began[i + 1] ?? performance.now()) - t) / 1000));
        await onFinishScan(
          {
            id: `livescan-${Date.now()}`,
            title: 'Scanned item',
            kind: 'video',
            aspectRatio: made.frames[0].width / made.frames[0].height,
            frames: made.frames,
            fps: 4,
            duration: Math.max(0.5, ...made.frames.map((f) => f.timestamp)),
          },
          undefined,
          { quality: 'solid', surfaceGapPct: null, scannedViews: made.filmed, kind: 'item', followed: made.followed, allSides: true, inHand: true, took, slow: slowly }
        );
        await dropHand();
        jot('built');
        return;
      }
    } catch (err) {
      console.error('Building the item from the hand scan stopped:', err);
      problemMet = err instanceof Error ? err.message : String(err);
      if (!stopped()) jot(`building stopped: ${problemMet}`);
    } finally {
      doing(null);
    }
    for (const url of kept) URL.revokeObjectURL(url);
    // Left half way: the recording waits for the next time
    if (stopped()) return;
    // From here on the screen itself offers it. After an error the pictures are still good, so they stay for another try
    if (problemMet === null) await dropHand();
    setWhyLost(problemMet);
    onJob(null);
    setPhase('lost');
    void pack?.().then(
      (copy) => !stopped() && setLost(asFile(copy)),
      (err) => {
        if (stopped()) return;
        jot(`packing failed: ${String(err)}`);
        setLost('failed');
      }
    );
  };

  /** After an error the same pictures get another go, otherwise it starts over with the camera */
  const anew = async () => {
    const kept = whyLost === null ? null : await keptHand();
    if (kept && kept.tries < 3) return finish(kept);
    reset();
    void openOutliner();
    onCamera(true);
  };

  if (phase === 'build') return null;

  if (phase === 'lost')
    return (
      <div className="pointer-events-auto fixed inset-0 z-20 flex items-center justify-center bg-[#090B0F] px-5">
        <div role="alertdialog" aria-label="The item could not be built" className="w-full max-w-sm rounded-2xl border border-white/12 bg-[#12161E] p-5">
          <div className="text-base font-semibold text-slate-100">{whyLost === null ? "Couldn't follow your item" : 'Something went wrong while building'}</div>
          <p className="mt-2 text-sm leading-relaxed text-slate-300">
            {whyLost === null
              ? 'Try again with good light. Hold the item well away from what is behind it, keep the phone still, turn it slowly, and let as much of it show as you can.'
              : 'This is a problem in the app, not in your scan. The pictures are still on this phone.'}
          </p>
          {whyLost !== null && (
            <p className="mt-2 text-xs break-words text-slate-400">Reason: {whyLost.slice(0, 160)}</p>
          )}
          <div className="mt-5 flex gap-2">
            <button
              type="button"
              onClick={() => void anew()}
              className="flex min-h-[46px] flex-1 items-center justify-center gap-2 rounded-xl bg-cyan-400 px-4 text-sm font-semibold text-slate-950"
            >
              <RotateCcw className="h-4 w-4" aria-hidden="true" />
              Try again
            </button>
            {lost === 'failed' ? null : lost ? (
              <SaveFileButton file={lost} shareLabel="Save recording" quiet />
            ) : (
              <div className="flex min-h-[46px] flex-1 items-center justify-center text-sm text-slate-400">Packing the recording</div>
            )}
          </div>
        </div>
      </div>
    );

  if (left && phase === 'aim')
    return (
      <div className="pointer-events-auto fixed inset-0 z-20 flex items-center justify-center bg-[#090B0F]/90 px-5">
        <div role="alertdialog" aria-label="Your last in-hand scan" className="w-full max-w-sm rounded-2xl border border-white/12 bg-[#12161E] p-5">
          <div className="text-base font-semibold text-slate-100">Your last in-hand scan isn't finished</div>
          <p className="mt-2 text-sm leading-relaxed text-slate-300">
            {left.kept.tries < 3
              ? 'It was closed while it was being built. The pictures are safe on this phone.'
              : 'It stopped several times, so this phone may not have enough memory for it. Save the recording to send it in.'}
          </p>
          {note && <p className="mt-2 text-sm text-amber-200">{note}</p>}
          <div className="mt-5 flex flex-col gap-2">
            {left.kept.tries < 3 && (
              <button
                type="button"
                onClick={() => {
                  const { kept } = left;
                  setLeft(null);
                  void finish(kept);
                }}
                className="flex min-h-[46px] items-center justify-center rounded-xl bg-cyan-400 px-4 text-sm font-semibold text-slate-950"
              >
                Build it now
              </button>
            )}
            {left.file === 'failed' ? (
              <p className="text-center text-sm text-amber-200">The recording can't be opened any more. Please scan again</p>
            ) : left.file ? (
              <SaveFileButton file={left.file} shareLabel="Save recording" quiet={left.kept.tries < 3} />
            ) : (
              <div className="flex min-h-[46px] items-center justify-center text-sm text-slate-400">Packing the recording</div>
            )}
            <button
              type="button"
              onClick={() => {
                setLeft(null);
                setNote(null);
                void dropHand();
                void openOutliner();
              }}
              className="flex min-h-[46px] items-center justify-center rounded-xl border border-white/12 bg-[#191F2B] px-4 text-sm font-medium text-slate-100"
            >
              Delete it and scan again
            </button>
            <CopyLogButton />
          </div>
        </div>
      </div>
    );

  const line =
    phase === 'aim'
      ? cameraReady
        ? (opening ?? note ?? 'Hold it up, away from what is behind it, then tap it')
        : 'Starting the camera'
      : phase === 'check'
        ? still?.busy
          ? 'Finding your item'
          : (note ?? (still?.marked ? 'Only your item should be bright. Tap a spot to add or remove it, then tap Start' : 'Tap your item'))
      : phase === 'pause'
        ? (note ?? 'Paused')
        : phase === 'full'
          ? "That's all this phone can hold. Tap Finish"
          : advice.line === TOO_DARK && flash === 'off'
            ? 'Too dark. Tap Flash at the top'
            : advice.line;

  return (
    <>
      <button
        type="button"
        aria-label="Tap your item"
        disabled={(phase !== 'aim' && phase !== 'check') || !cameraReady}
        onClick={(e) => void handleTap(e)}
        className="pointer-events-auto fixed inset-0 z-10 cursor-default"
      />
      {still && phase === 'check' && still.url && (
        <div className="pointer-events-none fixed z-[5] overflow-hidden" style={{ left: still.box.left, top: still.box.top, width: still.box.width, height: still.box.height }}>
          <img src={still.url} alt="" className="absolute inset-0 h-full w-full object-cover" />
          {still.marked && <img src={still.marked} alt="What will be scanned" className="absolute inset-0 h-full w-full object-cover" />}
        </div>
      )}
      {mark && still?.busy && (
        <span
          className="pointer-events-none fixed z-20 h-16 w-16 -translate-x-1/2 -translate-y-1/2 animate-ping rounded-full border-2 border-cyan-300"
          style={{ left: mark.x, top: mark.y }}
        />
      )}
      <div className="pointer-events-none fixed inset-x-3 top-[calc(max(0.625rem,env(safe-area-inset-top))+64px)] z-20 flex flex-col items-center gap-2">
        <div
          role="status"
          className={`max-w-[26rem] rounded-2xl px-4 py-3 text-center text-lg leading-snug font-semibold text-balance ${
            phase === 'film' && advice.warn ? 'bg-amber-400 text-slate-950' : 'bg-[#090B0F]/85 text-slate-50'
          }`}
        >
          {line}
        </div>
        {slow && phase === 'aim' && opening === null && (
          <div className="max-w-[26rem] rounded-xl bg-[#090B0F]/85 px-3 py-2 text-center text-sm leading-snug text-amber-200 text-balance">
            {isIPhone()
              ? 'Keep it short: 15 to 25 seconds is enough. Building then takes about 15 minutes on an iPhone, with this screen open'
              : slow.problem
                ? 'The fast way did not start, so building will take much longer'
                : 'The app closed while using the fast way last time, so it now uses the slow way. Building will take much longer'}
            {slow.problem && <span className="mt-1 block text-xs break-words text-slate-300">Reason: {slow.problem.slice(0, 140)}</span>}
            {!isIPhone() && <button
              type="button"
              onClick={tryFast}
              className="pointer-events-auto mx-auto mt-2 flex min-h-[44px] items-center rounded-xl border border-white/12 bg-[#191F2B] px-4 text-sm font-medium text-slate-100"
            >
              Try the fast way again
            </button>}
          </div>
        )}
      </div>
      <div className="pointer-events-auto relative z-30 mx-auto mt-auto w-full max-w-[780px] px-3 pb-[max(0.85rem,env(safe-area-inset-bottom))]">
        <div className="flex items-center justify-between gap-2 rounded-2xl border border-white/12 bg-[#12161E]/95 px-3 py-3 shadow-2xl">
          {phase === 'check' ? (
            <>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={reset}
                  aria-label="Start over"
                  className="flex min-h-[46px] min-w-[46px] items-center justify-center gap-2 rounded-xl border border-white/12 bg-[#191F2B] px-3.5 text-sm font-medium text-slate-100"
                >
                  <RotateCcw className="h-4 w-4" aria-hidden="true" />
                  {taps < 2 && 'Start over'}
                </button>
                {taps > 1 && (
                  <button
                    type="button"
                    disabled={still?.busy}
                    onClick={undoTap}
                    className="flex min-h-[46px] items-center rounded-xl border border-white/12 bg-[#191F2B] px-4 text-sm font-medium text-slate-100 disabled:opacity-40"
                  >
                    Undo last tap
                  </button>
                )}
              </div>
              <button
                type="button"
                disabled={!still?.marked || still.busy}
                onClick={begin}
                className="flex min-h-[46px] items-center gap-2 rounded-xl bg-cyan-400 px-6 text-sm font-semibold text-slate-950 disabled:opacity-40"
              >
                <Play className="h-4 w-4" aria-hidden="true" />
                Start
              </button>
            </>
          ) : phase === 'aim' ? (
            <button
              type="button"
              onClick={onBack}
              className="flex min-h-[46px] items-center gap-2 rounded-xl border border-white/12 bg-[#191F2B] px-4 text-sm font-medium text-slate-100"
            >
              Back
            </button>
          ) : (
            <>
              <div className="flex items-center gap-2">
                {phase !== 'full' && (
                  <button
                    type="button"
                    disabled={!cameraReady}
                    onClick={() => {
                      setNote(null);
                      setPhase(phase === 'film' ? 'pause' : 'film');
                    }}
                    aria-label={phase === 'film' ? 'Pause' : 'Resume'}
                    className="flex h-[46px] w-[46px] items-center justify-center rounded-xl border border-white/12 bg-[#191F2B] text-slate-100 disabled:opacity-40"
                  >
                    {phase === 'film' ? <Pause className="h-4 w-4" aria-hidden="true" /> : <Play className="h-4 w-4" aria-hidden="true" />}
                  </button>
                )}
                <button
                  type="button"
                  onClick={reset}
                  aria-label="Start over"
                  className="flex h-[46px] w-[46px] items-center justify-center rounded-xl border border-white/12 bg-[#191F2B] text-slate-300"
                >
                  <RotateCcw className="h-4 w-4" aria-hidden="true" />
                </button>
              </div>
              <div className="min-w-0 text-center">
                <div className="text-base font-semibold tabular-nums text-slate-100">{clock(seconds)}</div>
                <div className="text-xs tabular-nums whitespace-nowrap text-slate-400">{count} pictures</div>
              </div>
              <button
                type="button"
                disabled={seconds < 5}
                onClick={() => void finish()}
                className="flex min-h-[46px] items-center gap-2 rounded-xl bg-cyan-400 px-5 text-sm font-semibold text-slate-950 disabled:opacity-40"
              >
                <Check className="h-4 w-4" aria-hidden="true" />
                Finish
              </button>
            </>
          )}
        </div>
      </div>
    </>
  );
};

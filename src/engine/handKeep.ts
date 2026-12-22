import * as THREE from 'three';
import type { HandPicture } from './handScan';
import type { Tap } from './itemOutline';

/**
 * The last in-hand recording, kept on this phone until it has been built. Building takes a lot of memory, and a phone
 * that runs out closes the whole page without a word: with this the pictures are still there afterwards, and it is known
 * where it stopped. Nothing is sent anywhere, and it is wiped as soon as the item is finished.
 */
export interface KeptHand {
  pictures: Omit<HandPicture, 'load'>[];
  taps: Tap[];
  /** The step it was at last, 1 to 5; 0 before the first */
  step: number;
  /** How often building it was started */
  tries: number;
}

const NAME = 'depthforge-hand';
const TABLE = 'last';

function open(): Promise<IDBDatabase> {
  return new Promise((done, fail) => {
    const r = indexedDB.open(NAME, 1);
    r.onupgradeneeded = () => r.result.createObjectStore(TABLE);
    r.onsuccess = () => done(r.result);
    r.onerror = () => fail(r.error);
    r.onblocked = () => fail(new Error('in use'));
  });
}

/** Null when the phone won't store anything, as in private browsing: the scan then goes on without this safety net */
async function ask<T>(way: IDBTransactionMode, what: (t: IDBObjectStore) => IDBRequest<T>): Promise<T | null> {
  try {
    const db = await open();
    try {
      return await new Promise<T>((done, fail) => {
        const deal = db.transaction(TABLE, way);
        const r = what(deal.objectStore(TABLE));
        deal.oncomplete = () => done(r.result);
        deal.onerror = deal.onabort = () => fail(deal.error ?? r.error ?? new Error('stopped'));
      });
    } finally {
      db.close();
    }
  } catch (err) {
    console.warn('The recording could not be kept:', err);
    return null;
  }
}

type State = { step: number; tries: number };

export async function keepHand(pictures: HandPicture[], taps: Tap[], tries: number): Promise<void> {
  // The turning sensor's numbers go in plain, as a class does not survive being stored
  const list = pictures.map(({ time, width, height, sharp, speed, blob, quat }) => ({ time, width, height, sharp, speed, blob, quat: quat && [quat.x, quat.y, quat.z, quat.w] }));
  await ask('readwrite', (t) => {
    t.put({ step: 0, tries } satisfies State, 'state');
    return t.put({ pictures: list, taps }, 'scan');
  });
}

export async function noteHand(step: number, tries: number): Promise<void> {
  await ask('readwrite', (t) => t.put({ step, tries } satisfies State, 'state'));
}

/** Whether there is one, without opening it */
export async function hasKeptHand(): Promise<boolean> {
  return Boolean(await ask<State | undefined>('readonly', (t) => t.get('state')));
}

export async function keptHand(): Promise<KeptHand | null> {
  const state = await ask<State | undefined>('readonly', (t) => t.get('state'));
  if (!state) return null;
  const scan = await ask<{ pictures: (Omit<HandPicture, 'load' | 'quat'> & { quat: number[] | null })[]; taps: Tap[] } | undefined>('readonly', (t) => t.get('scan'));
  if (!scan?.pictures?.length) return null;
  return { ...state, taps: scan.taps, pictures: scan.pictures.map((p) => ({ ...p, quat: p.quat && new THREE.Quaternion().fromArray(p.quat) })) };
}

export async function dropHand(): Promise<void> {
  await ask('readwrite', (t) => t.clear());
}

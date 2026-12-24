import * as THREE from 'three';
import type { HandPicture } from './handScan';
import type { Tap } from './itemOutline';
import { jot } from './journal';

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

const deal = <T>(db: IDBDatabase, way: IDBTransactionMode, what: (t: IDBObjectStore) => IDBRequest<T> | void): Promise<T | undefined> =>
  new Promise((done, fail) => {
    const d = db.transaction(TABLE, way);
    const r = what(d.objectStore(TABLE));
    d.oncomplete = () => done(r ? r.result : undefined);
    d.onerror = d.onabort = () => fail(d.error ?? new Error('stopped'));
  });

/** Null when the phone won't store anything, as in private browsing: the scan then goes on without this safety net */
async function using<T>(what: (db: IDBDatabase) => Promise<T>): Promise<T | null> {
  try {
    const db = await open();
    try {
      return await what(db);
    } finally {
      db.close();
    }
  } catch (err) {
    console.warn('The recording could not be kept:', err);
    jot(`keeping the recording failed: ${String(err)}`);
    return null;
  }
}

/** `count` pictures are stored. Earlier versions stored them in a way that iPhones could not read back; those have no count */
type State = { step: number; tries: number; count: number };
type Stored = Omit<HandPicture, 'load' | 'quat' | 'blob'> & { quat: number[] | null; bytes: ArrayBuffer; kind: string };

/** So many pictures go in or out at once, as all of them together would take up a lot of memory */
const BATCH = 16;
const keyOf = (i: number) => `picture ${String(i).padStart(5, '0')}`;

/**
 * The pictures go in as plain bytes. As a Blob, an iPhone only stores a pointer to a file of its own, and after the page
 * was closed that file can be gone: the list is still there then, but none of its pictures opens.
 */
export async function keepHand(pictures: HandPicture[], taps: Tap[], tries: number): Promise<void> {
  await using(async (db) => {
    await deal(db, 'readwrite', (t) => t.clear());
    for (let i = 0; i < pictures.length; i += BATCH) {
      const some = await Promise.all(
        pictures.slice(i, i + BATCH).map(
          // The turning sensor's numbers go in plain, as a class does not survive being stored
          async ({ time, width, height, sharp, speed, blob, quat }): Promise<Stored> => ({
            time, width, height, sharp, speed, kind: blob.type, bytes: await blob.arrayBuffer(), quat: quat && [quat.x, quat.y, quat.z, quat.w],
          })
        )
      );
      await deal(db, 'readwrite', (t) => some.forEach((p, k) => t.put(p, keyOf(i + k))));
    }
    // Last, so that half a recording is never taken for a whole one
    await deal(db, 'readwrite', (t) => {
      t.put(taps, 'taps');
      t.put({ step: 0, tries, count: pictures.length } satisfies State, 'state');
    });
  });
}

export async function noteHand(step: number, tries: number, count: number): Promise<void> {
  await using((db) => deal(db, 'readwrite', (t) => void t.put({ step, tries, count } satisfies State, 'state')));
}

const stateIn = (db: IDBDatabase) => deal<State | undefined>(db, 'readonly', (t) => t.get('state'));

/** Whether there is one, without opening it */
export async function hasKeptHand(): Promise<boolean> {
  return Boolean((await using(stateIn))?.count);
}

export async function keptHand(): Promise<KeptHand | null> {
  return using(async (db) => {
    const state = await stateIn(db);
    if (!state?.count) return null;
    const taps = (await deal<Tap[]>(db, 'readonly', (t) => t.get('taps'))) ?? [];
    const pictures: KeptHand['pictures'] = [];
    for (let i = 0; i < state.count; i += BATCH) {
      const some = (await deal<Stored[]>(db, 'readonly', (t) => t.getAll(IDBKeyRange.bound(keyOf(i), keyOf(Math.min(state.count, i + BATCH) - 1))))) ?? [];
      for (const { bytes, kind, quat, ...p } of some) pictures.push({ ...p, blob: new Blob([bytes], { type: kind }), quat: quat && new THREE.Quaternion().fromArray(quat) });
    }
    return taps.length && pictures.length ? { step: state.step, tries: state.tries, taps, pictures } : null;
  });
}

/** What a finished step of building it found, so that this step need not be done again. `tag` tells whether it still fits */
export async function keepPart(name: string, tag: string, value: unknown): Promise<void> {
  await using((db) => deal(db, 'readwrite', (t) => void t.put({ tag, value }, `part ${name}`)));
}
export async function keptPart<T>(name: string, tag: string): Promise<T | null> {
  const part = await using((db) => deal<{ tag: string; value: T } | undefined>(db, 'readonly', (t) => t.get(`part ${name}`)));
  return part?.tag === tag ? part.value : null;
}

export async function dropHand(): Promise<void> {
  await using((db) => deal(db, 'readwrite', (t) => void t.clear()));
}

/** Notes on what the 3D work is doing. Silent in the app; test runs set __dbg to read along */
export const tell = (...what: unknown[]): void => {
  if ((globalThis as { __dbg?: boolean }).__dbg) console.log(...what);
};

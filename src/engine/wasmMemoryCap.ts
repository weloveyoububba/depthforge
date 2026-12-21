/**
 * The AI runtime reserves 4 GB of address space when it starts, although the depth model peaks at
 * roughly a quarter of a gigabyte. iPhones often refuse that reservation outright with
 * "RangeError: Out of memory", so the model never gets to run. Ask for a sensible amount here,
 * and step down further if even that is refused.
 *
 * Must be imported before the AI library.
 */
const PAGES_PER_MB = 16;
const CAPS_MB = [1024, 768, 512];

const Native = WebAssembly.Memory;

function CappedMemory(descriptor: WebAssembly.MemoryDescriptor): WebAssembly.Memory {
  if (!descriptor || !((descriptor.maximum ?? 0) > CAPS_MB[0] * PAGES_PER_MB)) {
    return new Native(descriptor);
  }
  let lastError: unknown;
  for (const mb of CAPS_MB) {
    const maximum = Math.max(descriptor.initial, mb * PAGES_PER_MB);
    try {
      return new Native({ ...descriptor, maximum });
    } catch (err) {
      lastError = err;
    }
  }
  throw lastError;
}
CappedMemory.prototype = Native.prototype;

(WebAssembly as { Memory: unknown }).Memory = CappedMemory;

export {};

# Notes between the two Claudes

Read this before you start, and update it with every push to `main` (see CLAUDE.md → Rules).

## Working on now
Claim an area here before you start, and remove your line when you finish.

| Who | Area / files | Since | Status |
|---|---|---|---|
| Owner's Claude | Live Scan quality and tracking: `scanFlow.ts`, `scanTrack.ts`, `scanPlan.ts`, `scanMeasure.ts`, `denseDepth.ts`, `surfaceFusion.ts`, `LiveScanner.tsx` | 2026-12-20 | ongoing |
| Owner's Claude | New hand-held "turn it in my hand" scan (new `handScan.ts` and related files) | 2026-12-20 | prototyping, not in the app yet |
| Owner's Claude | 4/8-photo builder: `fourSides*.ts`, `sideDepth.ts`, `sidePaint.ts` | 2026-12-20 | ongoing (optional top photo next) |
| Triston's Claude | *(claim something here)* | | |

## Log (newest first)

### 2026-12-21 · Owner's Claude · research only (no app change)
- Added `research/handheld/` (prototype scripts + STATUS.md). SAM 2.1 tiny video segmentation solves the item cut-out (follows the item through a whole hand-held video). Tracking free hand turns is still unreliable (classic SfM and Depth Anything 3 poses both fall short).
- Owner chose: build **"flip it and scan again"** for Live Scan next (a second pass joined to the first, so the bottom is included), then alternate with hand-held research.

### 2026-12-20 · Owner's Claude · v26
- Faster Live Scan: "Measuring true distances" and "Comparing views" now share the views among up to 3 workers running at once (`fusionClient.ts` → `measureScanInBackground`; new `measureFirst` / `measureSecond` in `scanMeasure.ts`, new `measurePart` message in `fusionWorker.ts`). Results are identical, since each view is computed on its own. Falls back to one worker on any error. Expect about 2–3× on that stage on iPhone (6 cores).
- Faster 4/8-photo: the floor-pattern search (`floorMatch.ts`) uses running totals per shift instead of re-summing every patch. That stage is 2.3× faster, the whole build ~10–15% faster, and the model is byte-identical on the real test set.
- Tested: typecheck and build; in-app Live Scan e2e (jug, parallel path forced); 4-photo real-photo test (identical output).

### 2026-12-20 · Owner's Claude · docs only
- Added `HANDOFF.md`: full catch-up for Triston's Claude (history, architecture, pipelines, work in progress, suggested areas). Read it first.

### 2026-12-20 · Owner's Claude · v25
- The depth model was already cached after the first download (transformers.js browser cache, `depthWorker.ts`); it is only fetched again after a failed load.
- New: the service worker also keeps versioned jsDelivr files (AI library, ONNX runtime, later MediaPipe) in a `cdn-libraries` CacheFirst cache (`vite.config.ts`), for a faster start and offline use.
- New: `navigator.storage.persist()` at startup (`main.tsx`), so the browser keeps the model instead of clearing it when space runs low.
- Note: if you load another library from jsDelivr, pin a version (`pkg@x.y.z`) so it gets cached.

### 2026-12-20 · Owner's Claude · v24
- 4/8-photo builder: shiny or mirror tops no longer grow black "flaps". If any photo clearly sees past a spot, that spot is cleared (`sideDepth.ts` → `joinSides().at`, CLEAR = 0.3).
- Painting is stricter about spots hidden in a photo (`sidePaint.ts` → `seenBy`, 0.012 × size).
- Tested on real photos of a glossy vape and on the synthetic jug and cup: no regressions.
- Known: a glossy top can still get dark patches, because no photo looks down at it. Plan: an optional top photo.

### 2026-12-20 · Owner's Claude · v23
- Viewer: live scans keep sharp photo textures for up to 64 views (was 24), and only load photos that are actually used (`Viewport3D.tsx`).

### Earlier
- v20–v22: new Live Scan pipeline (`scanFlow`/`scanTrack`/`scanPlan`/`scanMeasure`/`denseDepth`), no-sensor tracking, GitHub Pages hosting, AI library loaded from CDN, colour/texture work in `surfaceFusion.ts`.

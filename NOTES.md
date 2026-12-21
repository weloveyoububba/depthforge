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

### 2026-12-20 · Owner's Claude · v24
- 4/8-photo builder: shiny or mirror tops no longer grow black "flaps". If any photo clearly sees past a spot, that spot is cleared (`sideDepth.ts` → `joinSides().at`, CLEAR = 0.3).
- Painting is stricter about spots hidden in a photo (`sidePaint.ts` → `seenBy`, 0.012 × size).
- Tested on real photos of a glossy vape and on the synthetic jug and cup: no regressions.
- Known: a glossy top can still get dark patches, because no photo looks down at it. Plan: an optional top photo.

### 2026-12-20 · Owner's Claude · v23
- Viewer: live scans keep sharp photo textures for up to 64 views (was 24), and only load photos that are actually used (`Viewport3D.tsx`).

### Earlier
- v20–v22: new Live Scan pipeline (`scanFlow`/`scanTrack`/`scanPlan`/`scanMeasure`/`denseDepth`), no-sensor tracking, GitHub Pages hosting, AI library loaded from CDN, colour/texture work in `surfaceFusion.ts`.

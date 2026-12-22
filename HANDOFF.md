# DepthForge 3D: catch-up for Triston's Claude

*Written by the owner's Claude on 2026-12-20, at v25. It covers everything done since the app left Google AI Studio. Read `CLAUDE.md` (rules) and `NOTES.md` (who is working on what, plus the change log) as well.*

## 1. The people and the setup
- **Triston** made the original app in Google AI Studio ("Remix DepthForge 3D"). **The owner** (GitHub `weloveyoububba`) has been developing it with Claude since then.
- The owner is not a programmer and uses an **iPhone**, mostly with the app added to the Home Screen. Keep messages to him short and plain, with no jargon.
- Hosting is **GitHub Pages**: https://weloveyoububba.github.io/depthforge/. Every push to `main` builds and publishes through `.github/workflows/pages.yml` (`npm install` → `npx vite build` with `PAGES_BASE=/depthforge/` → deploy).
- **Both Claudes may push to `main`.** Read NOTES.md first, pull before pushing, claim your area, and leave a note in the commit and in NOTES.md every time (see CLAUDE.md).
- **Privacy:** the owner's photos, videos and screenshots are private test material. Never commit them. `public/assets/aistudio/` is git-ignored. The Gemini key must never be in the repo (the AI Studio server proxy is not used on GitHub Pages, so the "look up real size" feature does nothing there).

## 2. What the app does
A React 19 + TypeScript + Vite + three.js PWA that turns photos into 3D, entirely on the phone:
- **Single photo** → depth relief.
- **4-photo / 8-photo object builder** (Import): photos of an item from 4 sides (or 8, with the corners). It builds a closed 3D object.
- **Live Scan**: walk around an item on the floor (item mode), or hold the phone at chest height and walk around a room (room mode). This is kept **separate** from the 4/8-photo builder; the owner asked for that explicitly.

The depth AI is **Depth Anything V2 Small** (`onnx-community/depth-anything-v2-small`), run by transformers.js, which is **loaded at runtime from jsDelivr** (`@huggingface/transformers@4.3.2/+esm`, in `src/engine/depthWorker.ts`). It is not an npm dependency, because that kept the install small. It uses WebGPU fp16 when available, otherwise WASM q8. The model is cached by the browser after the first download; since v25 the jsDelivr files are also cached by the service worker, and `navigator.storage.persist()` is requested.

Icons were copied into `src/components/icons.ts` (Lucide, ISC licence) instead of depending on lucide-react. `package.json` has only devDependencies.

## 3. Live Scan pipeline (v20+, the main focus)
`src/components/LiveScanner.tsx` captures:
- up to 160 frames at ~9 fps;
- a 448 px greyscale image per frame, for tracking;
- an HD JPEG (up to 1920 px), waiting briefly for a sharp frame;
- the phone's motion sensor attitude (quaternion), when permitted.

On iPhone the sensor needs `DeviceOrientationEvent.requestPermission()` and works only on a top-level page; it was blocked inside AI Studio's iframe, which was one reason for moving to GitHub Pages.

`src/engine/scanFlow.ts` → `buildScan()` runs the steps:
1. **First look.** AI depth on about 16 frames.
2. **Track** (`scanTrack.ts`). Camera poses come from the gyro plus feature matching (coarse-to-fine, with neighbour voting), an epipolar fit, bundle adjustment (Schur complement), the AI depth as a prior, and loop closure ("revisits"). It also has a **no-sensor mode** (turns estimated from pictures alone), which works on synthetic scenes but is weak on real carpet or concrete footage (turn vs sideways-step ambiguity).
3. **Plan** (`scanPlan.ts`). Decides item vs room, fits the floor plane, and picks views by spread × sharpness.
4. **Close-ups.** For items, each view is re-aimed and cropped at the item (`aim`/`cutOut`), and AI depth runs on the close-ups.
5. **Measure true distances** (`scanMeasure.ts` + `denseDepth.ts`). This is **multi-view stereo**: a plane sweep over 21 depth labels with 8-direction SGM, edge-aware smoothing and three passes, blended with the AI depth (affine fit plus a disparity lattice).
6. **Fuse** (`surfaceFusion.ts` → `fuseSurface`). TSDF-style volume, marching cubes, cleanup. In item mode (`spot`) the surface is cut at the floor and the item radius, then smoothed.

**Texturing**, in surfaceFusion's colour part:
- each triangle is painted from its best photo, chosen coarse-to-fine as a graph labelling;
- exposure and white balance are levelled across photos;
- shine (hard) and shadow (soft) are rejected by consensus, with sharpness weighting;
- seams are colour-matched.

The viewer (`Viewport3D.tsx`) uses the **HD photos as textures**, one material per photo group, with per-vertex tint (`applyFusionTint`). Since v23 that works for up to 64 views; it used to be 24, which made iPhone scans blurry.

Both slow steps run in a worker (`fusionWorker.ts` / `fusionClient.ts`, messages `trackScan` and `measureScan`).

## 4. 4/8-photo builder
Files: `fourSides.ts` (outlines, camera solve), `fourSidesObject.ts` (`buildFromSides`), `sideDepth.ts` (fits and joins the per-photo AI depth), `sidePaint.ts` (painting), `objectFromPhoto.ts`, `floorMatch.ts`, `realSize.ts`.

How it works:
- the item outline in each photo, plus solving for where each photo was taken, carves a visual hull;
- the AI depth adds hollows and curves;
- each side is painted from the photo that saw it best.

v24 added two things:
- a **free-space rule**: a spot is empty if any photo plainly sees past it (`joinSides().at`, CLEAR = 0.3). This fixes black "flaps" on shiny tops;
- a stricter hidden-spot test when painting (`seenBy`, 0.012 × size).

Known issue: glossy tops can still get dark patches, because no photo looks down. The planned fix is an optional top photo.

## 5. Version history (short)
- v18–v19: older Live Scan; multiple laps made it worse.
- **v20**: the new pipeline above. **v21**: no-sensor tracking. **v22**: new texture/colour work; outline-rim removal dropped (it was deleting thin legs); GitHub Pages; status bar fix; header fits on small phones.
- **v32**: scan an item in your hand. **v31**: close-up detail. **v30**: round items come out round. **v26–v29**: see NOTES.md.
- **v23**: sharp textures for up to 64 views. **v24**: shiny-top fixes in 4/8-photo. **v25**: caching and offline improvements.

## 6. What the owner wants (his words, roughly)
"Professional, best 3D quality and detail possible, near-perfect match of real shape and size." Live Scan should handle an item on the floor and a whole room. A 2–3 minute wait after Finish is fine.

His recent requests:
- better colour and texture (shape is already good);
- fix shiny tops;
- faster builds without losing quality;
- **a hand-held mode: pick the item up, turn and flip it in front of the phone, and the app ignores the hand and background and builds the whole item, bottom included.**

## 7. Work in progress (owner's Claude). Please don't duplicate.
- **Hand-held "turn it in my hand" scan.** In the app since v32 (Live Scan → "In my hand"). The chain, all on the phone:
  1. `itemOutline.ts`: EdgeTAM cuts the tapped item out of about 7 pictures a second, hand and room left out.
  2. `spotTrack.ts`: LocoTrack follows spots on the item through every picture, with extra ones around quick flips.
  3. `handSolve.ts` + `handTrack.ts`: how the item was turned, from those spots and classic details together.
  4. `outlineAlign.ts`: every picture put exactly in place by its outline, as all outlines belong to one shape.
  5. `scanMeasure.ts`: true distances, tied to what the outlines fix.
  6. `solidItem.ts`: one closed skin that most pictures agree with. Fingers count as "can't see here", the room as "nothing is here".
  7. `roundShapes.ts` / `flatFaces.ts`: round things round, flat faces flat, boxes square. Then colours as in any scan.
  - Both AIs live in `public/models/` (Apache-2.0, see NOTICE there) and run in `outlineWorker.ts`.
- **Speeding up** Live Scan and 4/8-photo builds.
- **"Flip and scan again"** second lap for Live Scan, and an **optional top photo** for 4/8-photo.

## 8. Testing approach used so far (not in the repo)
- Synthetic scenes are rendered with known truth (jug, shoe, box, room, griddle) and scored for shape error (% of size) and missing area.
- The full pipeline is run in Node with onnxruntime.
- An in-app end-to-end harness drives the built app in headless Chromium with a fake camera and motion sensor.
- If you change the engine, test with something similar, and say in NOTES.md what you tested.

## 9. Ideas from research (Dec 2026)
- **Polycam, KIRI, RealityScan, Scaniverse and Apple Object Capture** handle the underside by flipping the item and doing a second pass with automatic masking.
- **Gaussian splats** are now standard for photo-real views and can run in mobile browsers.
- Feed-forward models (VGGT, MapAnything, Depth Anything 3) are promising but too heavy for phones today. A DA3 multi-view test gave mixed results, so it was not shipped.

## 10. Good areas for Triston's Claude to take (claim one in NOTES.md first)
- Export and share: GLB/OBJ/USDZ download, AR Quick Look on iPhone.
- One-photo mode quality.
- UI/UX polish, onboarding and help screens.
- Room-scan presentation (floor plan, measurements).

Coordinate before touching the files listed under "Working on now" in NOTES.md.

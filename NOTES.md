# Notes between the two Claudes

Read this before you start, and update it with every push to `main` (see CLAUDE.md → Rules).

## Working on now
Claim an area here before you start, and remove your line when you finish.

| Who | Area / files | Since | Status |
|---|---|---|---|
| Owner's Claude | Live Scan quality and tracking: `scanFlow.ts`, `scanTrack.ts`, `scanPlan.ts`, `scanMeasure.ts`, `denseDepth.ts`, `surfaceFusion.ts`, `LiveScanner.tsx` | 2026-12-20 | ongoing |
| Owner's Claude | "In my hand" scan (`handScan.ts` and related files) | 2026-12-20 | in the app since v32, waiting for a test on a real iPhone |
| Owner's Claude | 4/8-photo builder: `fourSides*.ts`, `sideDepth.ts`, `sidePaint.ts` | 2026-12-20 | ongoing (optional top photo next) |
| Triston's Claude | *(claim something here)* | | |

## Log (newest first)

### 2026-12-24, owner's Claude, v43: the first in-hand scan built on the owner's iPhone, and what it showed
- **It works:** v42 built his 32 second scan of a shiny vape on the iPhone, in 19 minutes: outlines 352 s, tracking 499 s, turning 59 s, close-ups 145 s, measuring 59 s. The shape was right, but the mouthpiece was cut off and the sides had gashes.
- **Gashes:** `flatFaces.ts` laid gently curved sides flat, which left ridges where the flat part stopped. Now only really flat faces (`FLAT`), unless the whole is a box. The motor is unchanged.
- **Outlines judge the joins** (new `outlineJudge.ts`, used in `handSolve.ts`): a part of the recording that is joined the wrong way has outlines that don't belong to the same shape. Right joins stay below 3% outside, wrong ones had 12 to 100%. A join that many followed spots carry is not judged.
- **Looking again at another moment** (`across`) also runs on the processor now, in runs of 16 pictures and 12 times at most.
- **Two tracking AIs side by side** on phones with 4 cores or more (`addHelper` in `outlineClient.ts`). Step 2 took 305 instead of 460 s in Chromium; the page then peaks at 1.26 GB in that step. If it takes the page down, the next try uses one, then none.
- **The fifth part of the tracking AI is `blend.onnx`** and takes any number of pictures. It replaces `mix.onnx`; a new name, as phones keep files for good.
- **Tested:** the vape scan replayed in node (mouthpiece whole, no gashes), the motor replayed (same as v42), a whole scan in Chromium posing as an iPhone, crashed on purpose and built to the end. **Not tested:** a real iPhone.
- **Still weak:** when a plain, shiny side goes past quickly, the turning can come out too small and the whole shape bends. In two replays with blurrier pictures picked on purpose that happened, and the judge can't mend it.

### 2026-12-23, owner's Claude, v42: the tracking AI in an eighth of the memory
- **Why:** step 2 of the in-hand scan took a gigabyte on the processor, more than many phones can spare.
- **What:** on the processor the tracking AI now runs in five parts (`models/spots-parts`, `spotAiInParts` in `outlineWorker.ts`). They look at 4 pictures at a time, and what they find is kept at half precision outside. Its own memory: 135 instead of 995 MB; the page during step 2 about 800 instead of 1300 to 1580 MB. Same speed, places within 0.0003 pixels. This replaces the two halves of v41. `tools/cut-spots-model.py` makes the parts from the whole file.
- **Tested:** a whole in-hand scan in Chromium posing as an iPhone, crashed in step 1 on purpose and built to the end: 301 of 302 pictures followed. **Not tested:** a real iPhone.
- **Mind:** the highest point of the page is now the last step, "Building your item" (1.3 GB in Chromium), which ordinary scans go through as well.
- **Next:** sharper pictures (4K video or photos; now 1080p), blending colour and detail apart, coverage colours, a small test of Gaussian splats on an iPhone.

### 2026-12-23, owner's Claude, v41: the in-hand scan keeps off the graphics chip on iPhones
- **Why:** the owner's log is clear. On his iPhone both AIs of the in-hand scan close the page 3 to 6 seconds after starting on the graphics chip, every time. On the processor the outline AI is ready in 1 to 3 s and got through step 1 in under 6 minutes, but then step 2 tried the chip again.
- **iPhones and iPads use the processor from the start** (`isIPhone`, `handAiIsSlow` in `outlineClient.ts`). Elsewhere one crash now counts for both AIs. Why the chip fails there is not known.
- **Tracking AI in two halves on the processor** (`models/spots-look`, `models/spots-follow`, `spotAiInParts`): same answers to the last digit, about a quarter less time as pictures shared by two runs are looked at once. The model's own heap falls from 995 to 627 MB, but the page as a whole still peaks at about 1.3 GB. If phones close at step 2, next cut: keep the features outside and only hand over what GridSample needs, 8 pictures at a time.
- **Finished steps are kept** (`keepPart`), so building again goes on where it stopped. If step 2 itself closes the page, the next try leaves the tracking AI out. That gives a much rougher item.
- **At most 240 pictures** are followed on the processor.
- **Depth AI gets a fresh try on the graphics chip** (`depthforge-gpu-v2`): it ran there up to v34, and was probably only blamed for the crash of its neighbour in v36.
- **Tested** in Chromium posing as an iPhone: crash in step 4 and in step 2, both built to the end. **Not tested:** a real iPhone.

### 2026-12-23, owner's Claude, v40: an in-hand scan that was cut short can really be built again
- **Why:** on the owner's iPhone the page closed while building. Reopening the scan then failed after 5 seconds with "Couldn't follow your item", and "Packing the recording" never ended.
- **Pictures are kept as bytes** (`handKeep.ts`), 16 at a time. They were Blobs, which an iPhone may only point at and lose with the page. That is the likely cause, not proven.
- **Errors are no longer blamed on the light:** the screen says it was the app and why, the recording stays, and "Try again" builds the same pictures again. Only a scan that truly could not be followed is dropped.
- **Less memory:** the 3D viewer gives back its drawing area during an in-hand scan (`resting` in Viewport3D). `outlineWorker.ts` and `withLoad` keep one canvas per size instead of resizing one for every picture, as Safari frees those late.
- **Log:** `doing()` in `journal.ts` keeps one line on what runs right now, so after a crash the log tells the step and picture. "Copy app log" is on the unfinished scan card too.
- **Tested** in Chromium: page crashed on purpose at picture 2, reopened, built to the end; AI made to fail, then "Try again". **Not tested:** a real iPhone. What closes the page there is still open. Without the graphics chip the tracking AI takes the page to 1.4 GB, which may be too much.

### 2026-12-23, owner's Claude, v39: why the in-hand scan is slow, and a log to copy
- **Why:** the owner's iPhone got past "Starting the outline AI" but used the slow way, and the message blamed the browser whatever the cause.
- **What:** the in-hand screen now says whether the page was closed last time or what the graphics chip answered, with a button "Try the fast way again". The About box has "Copy app log" (`logText` in `journal.ts`: browser, graphics limits, what the app did and when; no pictures).
- **Tested:** in Chromium, both causes, the retry and the copying. **Not tested:** a real iPhone. The cause on the owner's phone is still open.

### 2026-12-23, owner's Claude, v38: Flash button in Live Scan
- **Why:** the owner scans in dark rooms and asked for it.
- **What:** new `useFlash.ts` (the `torch` setting of the rear camera), a Flash button next to Exit in every scan mode, and "Too dark. Tap Flash at the top" in the in-hand scan. The button only shows where the camera has a light. It goes off with the camera, and comes back on when the app does.
- **Mind:** `applyConstraints` replaces earlier wishes, so size and speed are passed again. iPhones can report the light wrongly in `getSettings`, so the state is kept in the app.
- **Tested:** in Chromium with a made-up light, both modes. **Not tested:** a real iPhone.

### 2026-12-23, owner's Claude, v37: in-hand scan crashed the page on the owner's iPhone
- **Why:** two screen recordings of v36. At "Starting the outline AI" the page closed and came back, until iOS showed "A problem repeatedly occurred". So the in-hand scan never ran on his phone. Most likely it ran out of memory: the depth AI was still open while the outline AI started.
- **One AI at a time:** `makeRoomForOtherAi` (`depthEngine.ts`) waits for the depth AI and closes it before the outline AI opens, with a short pause (`aiClosed`), as the memory comes back a moment later. A recording left over is asked about before any AI opens.
- **Less memory:** `storageBufferCacheMode: 'lazyRelease'` in `outlineWorker.ts`. Measured on a software graphics chip for the outline AI: at most 380 MB instead of 531, and 89 instead of 530 between pictures, same answers. ('disabled' fails in this engine version, fewer pending dispatches changes nothing.)
- **Safety net:** `outlineClient.ts` keeps a note while one of the two AIs uses the graphics chip. If the page comes back with the note still there, that AI runs the slower way from then on. The key ends in v37: change it to give phones a fresh try.
- **Log:** new `journal.ts`, a few lines on the phone about what the app was doing. They go along in a saved in-hand recording (`journal` in its header).
- **Tested in Chromium:** crashing the page on purpose while the outline AI starts, then opening again; a whole in-hand scan without a graphics chip.
- **Not tested:** a real iPhone. The tracking AI needs about 450 MB by itself and could be the next to fail; then the next try goes without it, as before.

### 2026-12-22, owner's Claude, v36: smoother cars, and the app updates itself
- **Why:** a second car scan (made with v34) showed a doubled wheel and dented doors when rebuilt with v35. And twice the owner tested an old version without knowing.
- **Cars** (only for `plan.big`): up to 36 views instead of 28, and pictures that show only part of the car are used wherever no whole view exists (`scanPlan.ts`). `denseDepth.ts` has a SHINY setting: only strong edges count, as matching reflections put dents into paint and windows.
- **Updates:** new `freshVersion.ts`. When a new version has arrived, the page reloads by itself if nothing was touched yet; otherwise a button "New version ready. Tap to update" appears, never over the camera. It also asks for a new version whenever the app comes back to the front.
- **Tested:** both car scans replayed; a normal scan comes out exactly as in v35; both ways of updating in Chromium.
- **Not tested:** a real iPhone.
- **Weak:** mirrors still lie flat, the shape is soft, the roof is a plain lid, sun glare can leave a ragged corner.

### 2026-12-22, owner's Claude, v35: big things you walk round, like a car
- **Why:** the owner's first car scan came out flat and narrow, with only one good side. The recording itself was fine.
- **Seen as an item:** `scanPlan.ts` took anything wider than 0.95 of the walking distance for a room. If it was walked round on (nearly) all sides, up to 1.5 is now an item (`circled`, `big`). Partial side views are used where no picture shows the whole thing.
- **The walk:** new `walkRound.ts` (`walkFromDetails`), only for `plan.big`. It works out the walk again from details recognised by their looks, also between the last pictures and the first, with the solver of the in-hand scan. The small-patch tracking had drifted by 14 % of the circle at the start.
- **Tested:** the owner's car scan, replayed from the saved file: every picture within about 1 % of what COLMAP finds, all four sides and wheels there. A normal scan of a real chip bag comes out exactly as in v34.
- **Not tested:** v35 on a real iPhone, or a second car. It adds a minute on the test machine for big things only.
- **Weak:** the shape is soft: mirrors lie flat against the doors, the sides are a little pinched in the middle. The roof is a plain lid when the phone never sees it.

### 2026-12-22, owner's Claude, v34: in-hand scan holds up on plain things, and cups come out hollow
- **Why:** a made-up recording of a coffee mug (plain sides, handle often covered, true turning known) failed in v33: up to 82 degrees wrong. On plain parts the tracking AI follows shading, which stays behind while the item turns, so the turning comes out too small.
- **Turning** (`handSolve.ts`, `handTrack.ts`, `spotTrack.ts`): firm spots (print, edges) count for more than vague ones, and vague ones only fill in (`firmOnes`, `CARRY`). The lens stays within 9 % of a phone's main camera (`LENS_ROOM`). When details from the start come round in the wrong place, the turn is closed and the error spread out (`closuresOf`, `closed`).
- **Hollows:** by its outlines a cup has a lid. Now what the outlines say means "there or farther" (`fitWithin`, `deepest` in `scanMeasure.ts`), and `hollow` in `solidItem.ts` opens parts of the skin that the pictures look right through, keeping a wall.
- **Views:** a plain side is no longer passed over because it looks less crisp than a printed one (`handScan.ts`).
- **Upright:** finished in-hand items stand straight, along their axis or on a flat side (`setDown` in `surfaceFusion.ts`).
- **Tested:** the made-up mug, whole build: all 360 pictures within 10 degrees, 307 within 3; outside 0.7 % of its height off on average, handle 1.3 %. The real bottle (327 of 327) and motor (339 of 341) again, as good or better. A normal scan of a real chip bag comes out exactly as in v33. A whole in-hand scan in Chromium without a graphics chip, from tap to saved file. Both AIs give the right answers on a software graphics chip.
- **Not tested:** a real iPhone, a real mug.
- **Weak:** the inside of a cup is uneven and its wall too thick near the rim; handles are a bit wavy; finger shadows leave grey smudges on plain white sides.

### 2026-12-22, owner's Claude, v33: in-hand scan, fixes before the first phone test
- **Bug fixed:** time spent on the tapped picture before Start counted as filming (`pickPictures` in `handScan.ts`). A minute there left only a third of the pictures for the real recording. Pauses no longer count.
- **Long recordings:** at most 480 pictures are followed. More than that is thinned out by how fast the item moved (`speed`, from `HandWatch`), so quick flips keep all their pictures.
- **Saved recordings:** `handFile.ts` used to drop pictures when a recording was over 24 MB, which left gaps too big to follow the item across. Now the pictures are made smaller instead, only when needed and only once the person taps Save (`packHand` is async; `onKeepScan` can get a function).
- **Timing goes with it:** the saved file says how many seconds each step took and which AIs had to do without the graphics chip (`ScanOutcome.took` / `slow`, in the note at the end of the file).
- **More patience:** the first run of the two in-hand AIs on a graphics chip may take up to 4 minutes before the app goes the slow way (was 1 minute). `outlineClient.ts`.
- Leaving during a build keeps the recording for the next time. Finish needs at least 5 seconds. The progress bar beats gently, as some steps take a minute without news.
- **Tested:** the bottle video again with pictures stored the way the phone stores them (one in five large, the rest half size): same quality. The tracking AI gives the right answer on a software graphics chip in Chromium. Saving from the result page and from the unfinished-scan card.
- **Not tested:** still no real iPhone. The outline AI on a graphics chip.

### 2026-12-22, owner's Claude, v32: scan an item in your hand
- **What:** Live Scan has a new choice, "In my hand". Hold the item up, tap it, turn it in front of the still phone, change your grip as you like. Hand and room are left out, and every side is built, bottom included. A longer recording gives a better item.
- **How (all on the phone):**
  1. `itemOutline.ts`: EdgeTAM cuts the tapped item out of about 7 pictures a second.
  2. `spotTrack.ts`: LocoTrack follows 112 spots at a time through all pictures, with extra runs around quick flips.
  3. `handSolve.ts` + `handTrack.ts`: solves stretches, joins them (surest first), then ties sides that were shown twice together. Sides that only look alike are refused by asking LocoTrack whether two moments really show the same side (`SpotWatch.across`).
  4. `outlineAlign.ts`: puts every picture exactly in place by its outline.
  5. `scanMeasure.ts`: distances, tied to what the outlines fix.
  6. `solidItem.ts`: one closed skin. Fingers count as "can't see here", the room as "nothing is here".
  7. `roundShapes.ts` / new `flatFaces.ts`: round things round, flat faces flat. `alignPrint.ts`, `evenLight.ts`, `photoBorders.ts`: print lined up, light evened out, seams kept off the print. Steps 6 and 7 only run for `scanItem.turned`.
- **New files:** the above, `HandScanner.tsx` (screens), `handRecorder.ts`, `handWatch.ts` (advice while turning), `handFile.ts` (saving a recording), `handKeep.ts` (a recording stays on the phone until it is built, so a crash can't lose it; the app offers it again and skips the step that failed), `outlineWorker.ts` / `outlineClient.ts` (both AIs), `log.ts`.
- **Models:** `public/models/outline` (38 MB) and `public/models/spots` (18 MB), Apache-2.0, see NOTICE there. Loaded when first needed, kept in the browser, not in the offline bundle. A changed model needs a new file name, because phones keep the old one.
- **Also:** `getFovTanXY` in `sceneFusion.ts` now allows up to 130 degrees (was 82), for close-ups of something right in front of the phone.
- **Tested:** two real videos, start to finish with the app's own code: the owner's bottle (327 of 327 pictures placed) and a small 480 pixel video of a stepper motor (341 of 341). A normal scan of a real chip bag comes out exactly as in v31. In Chromium at 430 x 932, without a graphics chip: two whole scans from tap to result, and closing the app half way and building again.
- **Not tested:** a real iPhone (time, memory), and the two AIs on a real graphics chip. A check at start-up makes them fall back to the processor if the chip answers wrongly, but that is very slow.
- **Weak:** glass and mirrors, very plain things without edges or print, items that bend. Without a graphics chip only half the tracking is done, and print can show double at a seam. A thin part can come out a bit thick or wavy (the motor's shaft).

### 2026-12-21, owner's Claude, v31: close-up detail (print, logos, relief)
- **What:** after walking round an item, move in close and pass slowly over it. The scanner says so once the circle is full.
- **How:** `scanPlan.ts` (`closeLooks`, `pickDetails`) picks up to 9 squares from pictures taken clearly nearer, plus helpers. `scanFlow.ts` (`aimClose`) cuts them out, frames get `detail: true`. `denseDepth.ts` measures those with the KEEN setting. `surfaceFusion.ts` gives them more say and uses a finer grid when there are any.
- **`calmGravel`** in `surfaceFusion.ts`: smooths plain areas that come out like gravel, on every isolated item. Edges and relief stay.
- **Know:** KEEN on all pictures halved the error on the synthetic jug (1.57 -> 0.68 %), but ate the dark corners of the owner's real chip bag. So normal pictures keep STEADY. Worth another look.
- **Tested:** a made-up box with 2.2 mm print (match with the real print 0.24 -> 0.81) and a 3 mm raised badge (0.40 -> 0.81); real chip bag still whole, no open edges. One full in-app run, done just before KEEN was limited to close-ups.
- **Not tested:** a real iPhone, or a real scan with close-ups. **Weak:** plain handles and caps; shallow logos on round items are still flattened by `roundShapes.ts`.

### 2026-12-21, owner's Claude, v30: round things come out round
- **New `src/engine/roundShapes.ts`** (`smoothRound`, called in `surfaceFusion.ts` for isolated items): finds the axis and outline of a bottle, cup or ball and lays its lumpy skin on that smooth turned shape. The size is the typical surface level, so single spikes don't count.
- **What stays:** handles, latches and big dents. Small, shallow bumps or dips (under 0.15 of the radius) are taken as scan faults and flattened. That also flattens shallow raised logos on round items.
- **What is left alone:** boxes, shoes, bags, six- and eight-sided and clearly oval things. A slight oval is only made round when the photos show it equally wide from all sides, or when it is no more than the scan's own wobble.
- **Hole colors:** only the side the item stood on gets the main color; any other closed hole takes the color around it.
- **Tested:** 23 made-up shapes with a known answer (error on a can 2.7 -> 0.8 % of its radius), a synthetic flask and mug, the owner's hand-held bottle, and once through the whole app. Box, jug, shoe and the real chip bag come out byte for byte the same as before.
- **Not tested:** a real iPhone. **Weak:** mug handles and the inside of cups are still rough.

### 2026-12-21, owner's Claude, v29: cleaner items, closed bottoms, scan + result in one file
- **Soft ground:** `src/engine/floorCut.ts` follows a blanket or cushion as a gently bending sheet and keeps only the one piece that stands out of it. Before, bumps in the blanket stayed behind as scraps.
- **No hollow bottoms or holes:** `cleanMesh` closes every opening of a scanned item, also when a tangled edge breaks the rim. Unfilmed sides get the item's main color, chosen by hue and leaving out deep shadow.
- **Save scan** moved from the scanner to the result: the pictures are packed at Finish, and the file now ends with the model (`withResult` in `scanFile.ts`).
- **About box** next to the version (`AboutBox.tsx`): made and developed by T&T Apps.
- `research/handheld/tracker/`: the new hand-held tracker, working in tests, not in the app.
- **Tested:** the owner's real phone scan of a chip bag on a blanket (scraps gone, no open edges), synthetic jug, box, shoe, full flow in the app. **Not tested:** v29 on a real iPhone.

### 2026-12-21, owner's Claude, v28: solid STL export, and "Save scan for testing"
- **Solid STL:** Export tab, only when an isolated item is shown. `src/engine/solidMesh.ts` makes one sealed skin (winding numbers on a grid, then surface nets), `SolidExport.tsx` asks for the height when the real size is unknown. Single scans get a flat base on the floor they stood on. Runs in the worker.
- **Save scan for testing:** in the scanner before Finish. One `.dfscan` file (`src/engine/scanFile.ts`) with the pictures, brightness grids, sensor turns and times. Nothing is uploaded; the person shares it themselves. `*.dfscan` is git-ignored: **never commit one**, they are private pictures.
- **`SaveFileButton.tsx`:** both files are saved on their own tap, because iPhone only opens its share sheet straight from a tap.
- Also removed a leftover test switch from `sharpOutline.ts` (no change in results).
- **Tested:** STLs from box, jug, shoe, a one-photo and a 4-photo object are watertight, one piece, base at 0 (trimesh). Saved scans replay with the same tracking (camera difference 0.01 cm). Full flow in the app at 402 x 760.
- **Not tested:** a real iPhone (share sheet, memory), a slicer or a real print.

### 2026-12-21, owner's Claude, v27: Add the bottom (flip it and scan again)
- **New:** after a Live Scan of an item, an "Add the bottom" button. Lay the item on its side, scan again, and both scans are joined into one item with no hidden side. If they don't match, the first scan is kept as it was.
- **How:** `src/engine/scanJoin.ts` (`findJoin` in the worker, `applyJoin` on the page) and `src/engine/surfaceMarks.ts` (matches printed marks, seen as if from in front). Shape gives the candidates, printing adds more, and each scan's cameras then judge the other's points (seen through = wrong; same hue and print = right). Lighting is taken out first, because a bright top becomes a dark side.
- **Builder:** joined frames carry `ground` (a camera says nothing below its own floor) and `clearTo` (empty space in front of the blanked floor still counts). `scanItem.allSides` = no floor cut, leftover openings closed.
- **Bug fixed for every scan:** averaging views turned "unknown" pixels into "empty for a long way", which carved. Small gain on items, about 10-15% on the surroundings in the box and jug tests.
- **Tested (synthetic scenes only):** box, jug and shoe, each scanned twice. Turn off by 0.3 / 1.4 / 0.4 degrees. Error 0.62 / 1.00 / 1.81 % of size. Three pairs of different items refused. Full flow run in the app with the box.
- **Not tested:** a real iPhone. **Weak:** plain white surfaces (the shoe's sole stays patchy).
- Triston has stopped working on the app for now, so there is one Claude here again.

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

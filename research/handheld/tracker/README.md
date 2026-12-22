# Hand-held tracker (2026-12-21): works, not in the app yet
- `pictureMarks.ts` finds and matches details (SIFT), `twoViews.ts` has the solvers, `handTrack.ts` places all pictures together, `handFlow.ts` builds the model from the poses, `run.ts` is the node test harness (paths are sandbox-only).
- Result on the owner's bottle clip at 540 x 960, 15 pictures a second, outlines from SAM 2: 296 of 327 pictures in one map, middle error about 1 degree against a desktop reference (COLMAP, full size). First part alone: 162 of 166, 0.6 degrees.
- Not tested yet: with the hand left in the outlines, other items, speed on a phone (matching is the slow part).
- Still needed: outlines small enough for a phone (SlimSAM looks good, about 0.98 overlap in first tests, a few bad pictures), the recording screen, even light, wiring it all in.

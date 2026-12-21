# Hand-held scan prototype: status 2026-12-20
- handmask.py: MediaPipe landmarks → hand masks (web version tested via /home/claude/mp/www/run.py; hands JSON per video in /home/claude/real/inhand/{a,b}_hands.json).
- samseg.py: MobileSAM (test copy from npm liyu_sam, /home/claude/dl/liyu) prompted by hand negatives + depth/grid positives + previous-box follow-on + **colour memory** (Lab a/b histogram) + edge/skin rejection. Bottle video b: stable over frames 40–140 (incl. bottom). Masks: b/NNN.s.png.
- seg.py: older depth+GrabCut cut-out (works on vape over table, fails on couch).
- sfm2.py: ORB + incremental PnP map + BA + planar-safe start + jump check. Synthetic box: mirror/relief ambiguity drift after ~50 frames. Real bottle (FT=8 MSUF=.s.png FOV=65): starts, but places only 46/257 frames; matches fall off fast as the bottle turns.
- Next: denser/stabler features on matte items (lower FAST threshold, or optical-flow KLT tracks inside the mask between consecutive frames), keyframe relocalisation for re-grips, AI-depth relief check during tracking, then port to the app (MediaPipe + SlimSAM via transformers.js).
- Owner requirements: re-grip must keep tracking (mug handle); a longer scan should give better quality (no frame cap, keep the sharpest view per surface).

## Update 23:50
- samseg.py: hand test is now "covers most of the hand shape AND skin-coloured" (the item lies across fingers). Skin is a soft penalty only. Whole-object size is preferred. Bottle: clean whole-body cut-outs for frames 20–110 (incl. bottom); later frames sometimes shrink to the lower half or the cap (the follow-on box drifts) → next: re-run the grid search every ~10 frames and compare with the follow-on result.
- sfm2.py: optical-flow (KLT) tracks + ORB descriptors at the same points, triangulation from frames ≥8 apart, and a "bridge" (essential matrix from the last frame) when a new face has no 3D points. Real bottle: 124/257 placed, continuous 2–106 (was 46). Run: GAPT=8 TW=12 MSUF=.s.png BA=10 FOV=65 python3 sfm2.py real b

## Update 00:25
- samseg.py: takes a fresh look every 8 frames, or when the outline shrinks below 75% of the recent typical size; the follow-on outline now competes on its real score. Bottle frames 60–200 are mostly the whole body (some only the lower part). Frames 220–250 still pick just the cap when the bottle is held big and close → check the edge-touch penalty (0.15 if border > 0.04): it may kill the whole-bottle outline when the bottle is large. Try a softer edge rule when the outline is nearest in depth.

## Update 00:45
- Tried a softer edge rule for near outlines: it let the sleeve in. Reverted. The late-video cap-only problem stays.
- huggingface.co and storage.googleapis.com are now allowed. Next: try SAM2 (video version with memory tracking, e.g. onnx-community sam2 tiny) instead of hand-tuned scoring. It is built for exactly this follow-the-object-through-a-video problem.

## Update 01:15: SAM 2 works
- sam2vid.py: facebook/sam2.1-hiera-tiny through transformers Sam2VideoModel (CPU, about 5 s per frame at 360×640). Prompted once at frame 40 (POS points on the bottle + MediaPipe fingertip negatives), it follows the whole bottle through the entire video: sides, cap, bottom view, fingers excluded. Masks in b/NNN.v.png (every 2nd frame from 40). Run: POS=0.56:0.45,0.56:0.65,0.56:0.82,0.55:0.27 python3 sam2vid.py b 40 2
- The automatic first prompt is still needed (the app can't ask for manual points every time): use the samseg grid scoring on the first good frame, or a one-tap "tap your item" prompt.
- sfm2 on SAM 2 masks (OFF=39 STEP=1 GAPT=8 TW=12 MSUF=.v.png): continuous for frames 39–111, then lost when the bottle tips to show its bottom (fast move, new face). Next: during fast flips, chain the bridge over several frames (KLT survives at 10 fps only partly) or use SAM 2 masks plus AI depth for 3D-3D alignment (ICP of the depth point cloud inside the mask) to carry the pose across.
- Browser port: needs ONNX of the SAM 2 image encoder, mask decoder, memory encoder and memory attention (onnxruntime-web, WebGPU). Check the onnx-community / SharpAI exports for memory modules.

## Update 02:45: Depth Anything 3 for poses
- Classic tracking (sfm2 with map pieces and joins): 167/220 placed, but the joins are wrong (scale/offset), so the point cloud doesn't form one bottle. Not reliable for fast hand turns.
- da3pose.py: DA3-small (our ONNX) on cut-out keyframes (SAM 2 masks, background grey, square crop around the item, S=280 so 16 views fit in memory) outputs extrinsics + intrinsics + depth in one pass (~10 s on CPU). Convention: world = R^T (P - t). With 12 views, most agree within ~1–2% of item size and the fused cloud is clearly the bottle (cylinder + rounded end), with a second offset copy from 2–3 bad views (disagreement 8–12%).
- Next: drop views with disagreement > 5% automatically, then ICP-align them onto the consensus cloud (or rerun DA3 including them in a different group); then use those poses to drive measure + fuse (scanMeasure / surfaceFusion item mode) for a first real model from the video.
- Re-fit (rigid ICP onto the good views): 124: 6.4→4.2%, 152: 11.4→6.0%, 194: 8.5→8.4%. Even so, the fused cloud shows ghost copies (axes 1:0.88:0.55, not a clean cylinder): the nearest-neighbour agreement score is too forgiving, and DA3-small's poses are rough.
- Next options: (1) try DA3-base/large in the sandbox (HF reachable now) to see whether the poses become clean (accuracy ceiling), then decide on phone feasibility; (2) use the DA3 poses only as a start, then refine with feature tracks (KLT within runs) + bundle adjustment (sfm2 machinery), which fixes small pose errors well; (3) a better agreement check: render each view's depth from the others' fused surface.
- DA3-Base (onnx-community, 412 MB fp32): poses no cleaner than small on the masked, grey-background hand-turn frames (fanned copies with either convention). Intrinsics are per view, in pixels at the input size (fx≠fy). Likely out of training distribution (object turning on a grey background). Feed-forward poses alone are not enough here.

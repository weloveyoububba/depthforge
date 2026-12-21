# DepthForge 3D: guide for anyone working on this repo (people and AI assistants)

DepthForge 3D is a React 19 + TypeScript + Vite + three.js web app. It turns phone photos and live camera scans into 3D models, using on-device Depth Anything V2 (loaded at runtime from the jsDelivr CDN, `@huggingface/transformers`). It is live at https://weloveyoububba.github.io/depthforge/ and is mainly used on iPhone, added to the Home Screen.

## Rules (please follow)
1. **Collaborators: never push to `main`.** Every push to `main` publishes the live site through `.github/workflows/pages.yml`. Make a branch (`yourname-short-topic`), then open a pull request. The owner merges it. (Only the owner's own Claude publishes straight to `main`, with the owner's say-so.)
2. **Pull the latest `main` before starting**, and rebase or merge `main` into your branch before opening the PR.
3. **Claim work in GitHub Issues** before starting, so two people don't build the same thing. Keep each PR to one topic.
4. **Do not commit private media.** Never commit photos, videos or screenshots of the owner's things or home (`public/assets/aistudio/` is git-ignored for that reason), and never commit API keys or `.env` files.
5. **Keep the app working on iPhone Safari.** It has a low memory budget, no Node APIs in the browser, and the motion sensor needs permission (DeviceOrientationEvent.requestPermission).
6. **Bump `APP_VERSION`** in `src/App.tsx` only when the owner asks for a release.

## Areas currently being worked on by the owner's Claude (coordinate before changing these)
- Live Scan quality and tracking: `src/engine/scanFlow.ts`, `scanTrack.ts`, `scanPlan.ts`, `scanMeasure.ts`, `denseDepth.ts`, `surfaceFusion.ts`, `src/components/LiveScanner.tsx`
- Hand-held "turn it in my hand" scan mode (in progress)
- 4/8-photo object builder: `src/engine/fourSides*.ts`, `sideDepth.ts`, `sidePaint.ts`

## Layout
- `src/App.tsx`: main app, top bar, modes
- `src/components/`: UI. `Viewport3D.tsx` (three.js viewer), `LiveScanner.tsx` (camera scan), `icons.ts` (Lucide icons copied in, ISC licence)
- `src/engine/`: all the 3D work. Depth AI runs in `depthWorker.ts`; heavy fusion runs in `fusionWorker.ts` via `fusionClient.ts`.
- `src/types/studio.ts`: shared types (`DepthFrame` etc.)

## Build and check
```
npm install
npx vite build                           # production build into dist/
npx -y typescript@7 --noEmit -p .        # type check
npx vite                                 # local dev server
```
For GitHub Pages the workflow builds with `PAGES_BASE=/depthforge/`. Asset URLs must use `import.meta.env.BASE_URL`, never a leading `/`.

## Style
Plain, readable TypeScript; comments explain *why*. Messages to the user should be short, plain language, with no jargon.

# DepthForge 3D: guide for anyone working on this repo (people and AI assistants)

DepthForge 3D is a React 19 + TypeScript + Vite + three.js web app. It turns phone photos and live camera scans into 3D models, using on-device Depth Anything V2 (loaded at runtime from the jsDelivr CDN, `@huggingface/transformers`). It is live at https://weloveyoububba.github.io/depthforge/ and is mainly used on iPhone, added to the Home Screen.

**New here? Read `HANDOFF.md` first (full catch-up), then `NOTES.md`.**

## Rules (please follow)
Two Claudes work on this app: **the owner's Claude** and **Triston's Claude** (Triston made the original app). Both may push straight to `main`, and every push to `main` publishes the live site through `.github/workflows/pages.yml`. So:

1. **Read `NOTES.md` and pull the latest `main` before you start.** `git pull --rebase` again right before every push. Never force-push, and never rewrite history on `main`.
2. **Check `NOTES.md` → "Working on now" before touching a file.** If the other Claude has claimed an area, don't change it. Leave a note in NOTES.md asking, or tell your owner. Claim your own area there (in its own small commit) before you start.
3. **Every push to `main` must leave a note for the other Claude:**
   - a clear commit message: the first line says what changed; the body gives what changed, why, which files, what was tested, and anything the other Claude must know;
   - **and** a new entry at the top of `NOTES.md` → "Log" (date, who, version, the same key points).
4. **Only push working code.** `npx vite build` and `npx -y typescript@7 --noEmit -p .` must pass. Test what you changed. If a push breaks the site, fix it or revert your own commit straight away.
5. **Keep each push to one topic.** Prefer small pushes over big ones, so the other Claude can follow them and merge easily.
6. **Do not commit private media.** Never commit photos, videos or screenshots of the owners' things or homes (`public/assets/aistudio/` is git-ignored for that reason), and never commit API keys or `.env` files.
7. **Keep the app working on iPhone Safari.** It has a low memory budget, no Node APIs in the browser, and the motion sensor needs permission (DeviceOrientationEvent.requestPermission).
8. **Version:** bump `APP_VERSION` in `src/App.tsx` (v24 → v25 …) when you publish a user-visible change, and say so in the log.

## Areas (see NOTES.md for who is working on what right now)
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

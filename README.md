# DepthForge 3D

Turn photos and live phone scans into 3D models, right in the browser. Depth is worked out on the phone itself.

**Open the app:** https://weloveyoububba.github.io/depthforge/

- **Live Scan:** walk slowly around an item (or through a room) and tap Finish.
- **Photos to 3D:** one photo, or 4 or 8 photos taken around an item.

Every change to the `main` branch is built and published automatically (see `.github/workflows/pages.yml`).

Notes
- The real-size lookup with Gemini needs a server and is not available on GitHub Pages.
- Icons are from [Lucide](https://lucide.dev) (ISC license). The depth AI is Depth Anything V2 Small, loaded from Hugging Face when the app runs.

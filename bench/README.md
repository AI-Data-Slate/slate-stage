# Benchmark

Headless Blender render benchmark for the E0 kickoff. Committed artifacts:

- `bench_scene.py` — `build(profile)` builds a representative 2.5D cutout set: three
  alpha-textured character cards, a room box, six flickering point lights, a fog
  volume (`eevee_full` only), and a DOF camera doing a 5 s dolly.
- `run_bench.py` — renders 48 frames (1920x1080) for one profile inside Blender and
  writes `results/<host>-<profile>.json` (wall time, sec/frame, engine, device).
- `batch.py` — loops the three profiles for one host and encodes a 5 s NVENC /
  VideoToolbox MP4 plus a 3x2 contact sheet.
- `cards/*.png` — downscaled (≤256 px) crops of approved youtube-pilot art
  (`adept_v3`, `skull_mk3`, `scum_v2`); full-res art is never committed here.
- `results/*.json` — committed numbers per host/profile (see `docs/HOSTS.md`).
- `qa/*.png` — committed contact sheets (one per host) for vision QA.

`out/` (frames, MP4s) is gitignored build output. Profiles:

- `eevee_fast` — EEVEE, no volumetrics.
- `eevee_full` — EEVEE, volumetrics + soft shadows.
- `cycles_64` — Cycles, 64 spp + denoise, OptiX (Windows) / Metal (macOS).

Run via `media-run` (never on omarchy/skavenblight/squig):

```
media-run run --target gaming --free-gpu --dir <worktree> --sync bench -- \
  python bench/batch.py gaming
media-run run --target mbp   --dir <worktree> --sync bench -- \
  python bench/batch.py mbp
```

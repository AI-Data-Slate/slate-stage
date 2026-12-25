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

Run via `media-run` (never on omarchy/skavenblight). squig is allowed for this benchmark, but a direct
run takes no lease by itself (only the render queue does), so claim one and release it after:

```
media-run run --target gaming --free-gpu --dir <worktree> --sync bench -- \
  python bench/batch.py gaming
media-run run --target mbp   --dir <worktree> --sync bench -- \
  python bench/batch.py mbp

box-lease claim squig --reason "slate bench"   # prints lease_id
media-run run --target squig --dir <worktree> --sync bench --sync blender -- \
  python bench/batch.py squig --profile eevee_full
box-lease release squig --lease <lease_id>
```

## Show profile kill line (SS-SET1, 12 lights, 1080p, 48 frames)

`batch.py <host> --profile NAME ... --lights N` runs only the named profiles with an N-light
bank (total energy constant: per-light energy x `6 / N`; N = 6 is the legacy bank). Runs are
tagged `<profile>-l<N>`: frames in `bench/out/<host>/<profile>-l<N>/`, result in
`results/<host>-<profile>-l<N>.json` with `"lights": N`. Without `--profile` the legacy loop runs
unchanged.

- `eevee_show` — `blender/profiles.py` `show`: EEVEE, 8 TAA samples, 8 volumetric samples at tile
  size 8, 1 shadow ray / 2 steps, no volumetric shadows, raytracing and fast GI off, DOF on.
- `eevee_show_ref` — the `eevee_full` scene with Standard view transform and 64 TAA samples (the
  untuned reference, same colour management).

| Host | `eevee_show` s/f | `eevee_show_ref` s/f | SSIM mean / worst (7 frames) |
|---|---:|---:|---:|
| gaming RTX 3080 | 0.3835 | 1.639 | 0.9901 / 0.9887 |
| mbp M4 Max | 0.574 | 3.962 | 0.9860 / 0.9816 |

Gate (gaming): `sec_per_frame <= 1.0` and SSIM >= 0.97 — passed, and the `<= 0.5` goal is met.
First tried 16 samples / 16 volumetric samples / tile 4: 0.771 s/f, SSIM 0.9937. Check with
`python -m slate_stage.qa.ssim --ref bench/out/gaming/eevee_show_ref-l12 --test
bench/out/gaming/eevee_show-l12 --frames 1,9,17,25,33,41,48 --min 0.97 --json`.
EEVEE logs "Shadow buffer full" on both profiles at 12 lights; the SSIM gate still passes.

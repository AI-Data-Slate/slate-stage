# Headless render hosts

**No host reached the 1080p `eevee_full` target of 1 frame/s.** Gaming was closest at 0.65 frames/s. Stop tuning this baseline; choose a lower-resolution EEVEE trial, slower Cycles-only rendering, or a Godot spike before sizing production.

| Host (GPU / system RAM) | EEVEE fast (s/frame) | EEVEE full (s/frame) | Cycles 64 (s/frame) | Suggested use |
|---|---:|---:|---:|---|
| gaming (RTX 3080 12 GB VRAM) | 1.2448 | 1.5286 | 12.9502 | First choice for EEVEE |
| mbp (M4 Max / 36 GB) | 2.1708 | 2.3358 | 8.9231 | Fastest tested Cycles host |
| felix (M4 / 24 GB) | 13.0432 | 15.2106 | 21.3096 | Overflow, not primary renderer |

One 48-frame animation per cell, Blender 5.3.1, 1920×1080. Wall time includes PNG writes and first-frame render setup but excludes process launch, scene construction and encoding. No warm-up or best-of selection. The 5 s dolly plays at 48/5 fps; playback duration is not render speed. See [raw results](../bench/results/) and [six-frame sheets](../bench/qa/). macOS RSS is a process high-water mark (bytes), not dedicated VRAM. Windows peak memory was not sampled.

squig (M5 Pro, Blender 5.3.1) has one leased 48-frame `eevee_full` run, 2026-12-25: 2.7544 s/frame
([record](../bench/results/squig-eevee_full.json), [sheet](../bench/qa/squig.png)), with a 5 s
VideoToolbox MP4. `eevee_fast` and `cycles_64` are not measured. This bench rate does not set its
`stage_build` weight; see below.

## Render targets (`stage_build --target`)

`--target` takes `mbp`, `gaming`, `felix`, `squig` or any `+` combination (`gaming+felix`, `mbp+gaming+squig`); the default stays `mbp+gaming`. `stage_build` takes no box lease itself; see [Leases](#leases) before targeting squig. squig's weight is 0.23 s/frame, level with `mbp`: on the same EP18 scene_01 run at engine `0bb2044` (2026-12-25) it rendered 2,244 frames at 0.483 s/frame against mbp's 0.482, with matching frames (per-shot average PSNR 89 dB or better; lowest single frame 82 dB). felix is a weighted overflow host: shots are assigned longest-first by projected finish time, with planning weights `mbp` 0.23, `gaming` 0.34 and `felix` 0.50 s/frame (`HOST_SEC_PER_FRAME`), so it takes less work than the faster hosts. Only the ratios matter. felix's weight comes from a like-for-like run of EP18 scene_01 (2,244 frames, `show`, 1920×1080, `stage_build` from media-worker, 2026-12-23): mbp 0.482 s/frame and felix 1.045 s/frame, so 0.23 × 1.045 / 0.482 = 0.50. Those figures include per-shot sync and Blender start-up; the `mbp` and `gaming` weights are unchanged. The table above is the older `bench/batch.py` scene and does not set these weights. The weight is not a size limit: once the others have enough queued, felix can be given a long shot. Every host in the target is preflighted when there is work to render, including one that ends up with no shots, so leave an unreachable host out of `--target`. Checkout, scene, input and output paths may use only letters, digits, space and `_.+@=,/-`, because they are passed to remote shells.

### Leases

squig also serves local models, so hold its box-lease for the whole build. Do not pre-lease gaming: each gaming job runs with `--free-gpu`, which claims the gaming lease itself and fails if someone else (including you) already holds it.

With `farm`, which claims, renews and releases the lease for you (`<job>` is a new lower-case job name; `<checkout>` is an absolute path under `~/lab` with its `.venv`):

```sh
farm run <job> --push <checkout> --cwd <checkout> --lease squig -- \
  /usr/bin/env SLATE_LAB_ROOT=/home/ilintner/lab <checkout>/.venv/bin/python -u -m slate_stage.tools.stage_build \
  --scene <scene.yaml> --out <out-dir> --target mbp+squig
```

By hand, claim before the build, renew before the 60-minute lease runs out (each renewal below sets 60 minutes from now) and release with the same ID afterwards, also when the build fails:

```sh
box-lease claim squig --reason "slate stage_build"   # prints lease_id
box-lease renew squig --lease <lease_id> --ttl 60m   # repeat while the build runs
box-lease release squig --lease <lease_id>
```

## Reproduce

From the worktree, run `~/lab/bin/media-run run --target mbp --dir "$PWD" --sync bench -- python bench/batch.py mbp`. Substitute `felix` at both positions for the other Mac. Both used `/Applications/Blender.app/Contents/MacOS/Blender` (Homebrew cask), EEVEE Metal and Cycles GPU Metal. Keep hosts awake; both had an active console login. Logged-out operation wasn't tested.

On Windows 11, `~/lab/bin/media-run run --target gaming --free-gpu --dir "$PWD" --sync bench -- python bench/batch.py gaming` **worked over plain SSH**. The portable binary is `%USERPROFILE%\tools\blender-5.3\blender.exe`. Blender reported the RTX 3080 through Vulkan for EEVEE and OptiX for Cycles. No interactive scheduled task was necessary or tested. `tools/hosts/gaming_run.ps1` wraps the same batch. `--free-gpu` paused Bonsai and unloaded Ollama; free-up left 44 MiB used. After restore, both llama-server processes were present and VRAM usage was back to about 10 GiB.

Frames and hardware-encoded MP4s (NVENC or VideoToolbox) stay in `bench/out/<host>/`; only the downscaled QA sheets, source thumbnails and JSON are versioned. For a clean rerun, use a fresh output directory. All three contact sheets showed intact silhouettes, visible haze and subtle light variation. EEVEE reported shadow-buffer overflow; missing shadow detail is possible even though the sheets showed no obvious clipping. These measurements describe this scene, not a guarantee for finished sets.

## Colab burst lane (spike 2026-12-10)

**L4 and G4 were unavailable**: both returned HTTP 503 on allocation (capacity). Per the colab-operator fallback rule, the spike ran on **T4** instead. Results are in `bench/results/colab-t4-*.json`; capacity errors in `colab-g4-capacity-error.json` and `colab-l4-capacity-error.json`.

| GPU | EEVEE fast (s/frame) | EEVEE full (s/frame) | Cycles 64 (s/frame) |
|---|---:|---:|---:|
| T4 (Colab, Xvfb + NVIDIA GLX) | 17.94 | 6.38 | ~59.6 (6 frames only) |

Blender 5.3.1 Linux tarball, 1920×1080, 12 frames per profile (not 48; spike budget). EEVEE needed `xvfb-run -a -s '-screen 0 1920x1080x24'` plus `__GLX_VENDOR_LIBRARY_NAME=nvidia`; plain EGL fell back to Mesa llvmpipe software renderer. Cycles used OptiX.

**CU cost**: 0.44 CU total for the whole spike (balance 3521.99 → 3521.55), far below the 40 CU spike cap and 300 CU/month program cap. Startup overhead (tarball download ~3 s, extract ~33 s, repo clone ~1 s) is not billed as GPU time but adds ~37 s wall clock per session.

**Recommendation**: Colab T4 is **slower than every local host** for this scene (gaming EEVEE fast 1.24 s/frame, mbp 2.17 s/frame). Do not burst to Colab T4 for EEVEE or Cycles. Revisit when L4/G4 capacity allows a rerun; those GPUs may change the calculus for Cycles hero shots, but the measured T4 numbers justify keeping local hosts as the default. For now, use Colab only for exceptional long-running episodes that exceed local VRAM/RAM, and only after re-measuring on the actual accelerator.

The spike script patched `bench_scene.py` on the VM at commit `6b0624a`; that patching is gone. Linux/OptiX device selection now lives upstream in `blender/profiles.py` (see `## Linux/Colab`), and `tools/colab_render.py` is a plain director render (`--scene`, `--profile`, `--frames`, `--ref`) that packs `preview*.png` into a tar. Launch it with `media-run run --target colab` (dry-run until a live run is budgeted).

## EEVEE `show` profile (SS-SET1 kill line, re-checked)

**Passed.** With 12 point lights at 1080p the tuned `show` profile (`blender/profiles.py`: 8 TAA
samples, 8 volumetric samples, volumetric tile size 8, 1 shadow ray / 2 steps, volumetric shadows,
raytracing and fast GI off) renders gaming at **0.3835 s/frame (2.6 fps)** against 1.639 s/frame
for the untuned 64-sample reference of the same scene, SSIM mean **0.9901** (worst 0.9887) over
frames 1,9,17,25,33,41,48. Gate was `<= 1.0 s/f` and SSIM `>= 0.97`; the `<= 0.5 s/f` goal also holds.
mbp: 0.574 s/f vs 3.962 s/f, SSIM 0.9860 (reported, not gated). An earlier setting (16 / 16 / tile 4)
gave 0.771 s/f, SSIM 0.9937. Results: `bench/results/<host>-eevee_show[_ref]-l12.json`; legacy
results above are unchanged.

## The real set on the `show` profile (SS-SET1 Ticket 6)

Kill line **confirmed on the real set**: all four reliquary cameras render on `gaming` at `<= 1.0 s/f` (worst 0.3395 s/f, 1920x1080, `--hide-cast`, 96 frames, 12 candle lights, incense volume, embers, CRT glass and post). `sec_per_frame = (wall_96 - wall_1) / 95`, so the one-off scene build and Blender start-up are excluded. The director had never run on `gaming` before: `tools/render_scene.py --ensure-site` built `.bsite/` there with Blender's own Python (`python.exe -m pip install --target .bsite PyYAML pydantic Pillow`) and the render ran first time.

| camera | gaming s/f | mbp s/f |
|---|---|---|
| cog_wide | 0.3395 | 0.2278 |
| cog_close | 0.3342 | 0.2292 |
| cog_gap | 0.3380 | 0.2349 |
| cog_feed | 0.3395 | 0.2215 |

Results: `bench/results/<host>-set_reliquary_<cam>-show.json`. These sit next to the Ticket 1 bench numbers above (`gaming` 0.3835 s/f for the 12-light bench scene; `mbp` 0.574 s/f): the real set is faster than the bench scene on both hosts, and `mbp` is now the faster host at 1080p. Launch with `tools/render_scene.py` through `media-run` (`--free-gpu` on `gaming`); pull `bench/results/<file>` and `out/<host>/<cam>` separately (a directory pull fails when the local directory already exists).

Look notes, not gated here (`SS-SLICE`): hosts read dark inside the set under EEVEE (Principled cards, no key light), and `plate_parity` (informational) reports SSIM 0.74 on `cog_close` against the 0.85 target.

## Linux/Colab

`blender/profiles.py` selects the Cycles backend per OS (`cycles_backend()`): `OPTIX` on Windows **and Linux**, `METAL` elsewhere. `enable_cycles_device(scene)` is the single device-selection path used by the `hero` profile and `bench/bench_scene.py`.

`profiles.device_check` is the proof that a render ran on the GPU you think it did:

- **Cycles**: at least one `OPTIX` device must enumerate, else `RuntimeError`.
- **EEVEE on Linux**: needs Xvfb + NVIDIA GLX (`xvfb-run -a -s '-screen 0 1920x1080x24'`, `__GLX_VENDOR_LIBRARY_NAME=nvidia`). A `llvmpipe`/software renderer raises `Software renderer`, and a non-NVIDIA vendor raises `Unexpected EEVEE vendor`.

`bench/run_bench.py` and `bench/bench_scene.py` read `SLATE_BENCH_FRAMES` (default 48) and `run_bench.py` accepts `--lights N --frames N`. The recorded `bench/results/*.json` baselines are valid only at 48 frames; a shorter run exercises the pipeline but is not comparable. Compare a replay with `uv run python -m bench.check_results --host <host> --profile <profile> --new <json> --check`: exit 0 when `abs(new - recorded) / recorded <= 0.10` on `sec_per_frame`, 1 on breach, 2 on unusable input. The 10 % band is a chosen acceptance threshold, not a measured run-to-run spread.

No new timing rows are recorded here; Linux/Colab timings belong to `SS-PIPE.5`.

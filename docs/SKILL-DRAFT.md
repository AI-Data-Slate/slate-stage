# Draft: `blender-stage` Hermes skill

Proposed content for a shared skill (media-builder, coder-claude, reviewer). **Not created yet**: this
file is the draft; a later card turns it into `~/lab/skills/objects/blender-stage-*/SKILL.md` after review.

```yaml
name: blender-stage
description: "Use when building or rendering Slate Stage Blender scenes."
tags: [blender, eevee, render, slate-stage]
```

## When to use
Any card on board `slate-stage` or any work that runs Blender headless for AI Data Slate: scene.yaml
edits, director/rig/set code, previews, final renders, benchmarks, Colab bursts.

## Hard rules
- omarchy is the control plane: no Blender, no renders, no full test suites there. Tests:
  `skrun -- 'uv run ruff check . && uv run pytest -q'` from the worktree. Renders only through
  `~/lab/bin/media-run` on gaming, mbp, felix or squig. Never render on skavenblight. squig also serves
  local models: the render queue takes its own lease; any other run (`stage_build`,
  `tools/render_scene.py`, `bench/batch.py`) holds the squig lease itself (`docs/HOSTS.md`, Leases).
- `.blend` files are build outputs. Scenes are `scene.yaml` + committed `bpy` Python. Large binaries
  (frames, EXR, MP4, full-res art) never go in git; `out/` is gitignored.
- Character art comes only from approved youtube-pilot assets (`adept_v3`, `skull_mk3` R045, `scum_v2`).
  Never redraw off-model, never mirror an asymmetric character (the validator rejects `mirror: true` on
  asymmetric rigs; rig gates check `scale.x > 0`).
- Spend: art/3D cap 30 USD for the program (subscription models first, log in `budget/ledger.jsonl`);
  Colab cap 300 CU/month (log in `budget/colab.jsonl`). Anything beyond: owner gate.

## Host matrix (measured 2026-12-10, Blender 5.3.1, 1080p bench, s/frame)
| Host | Blender | EEVEE full | Cycles 64 | Use |
|---|---|---:|---:|---|
| gaming RTX 3080 12 GB, Win 11 | `%USERPROFILE%\tools\blender-5.3\blender.exe` (portable) | 1.53 | 12.95 | EEVEE finals |
| mbp M4 Max 36 GB | `/Applications/Blender.app/Contents/MacOS/Blender` (brew cask) | 2.34 | 8.92 | EEVEE finals, Cycles hero, previews |
| felix M4 24 GB | same path (brew cask) | 15.21 | 21.31 | previews, QA sheets, Rhubarb |
| Colab T4 | 5.3.1 Linux tarball, SHA256-pinned | 6.38 | ~59.6 | not used by default |
| skavenblight | none (by rule) | - | - | Rhubarb 1.14.0, faster-whisper, cues, tests |

These are untuned factory-default numbers. Use `bench/results/*-eevee_show.json` once SS-SET1 ticket 1
lands; PLAN.md §4 is the routing source of truth.

## Procedures
1. **Validate first (omarchy or skrun):** `uv run python -m slate_stage.validate scenes/<scene>.yaml`.
2. **Preview + QA (render host):**
   `blender -b --factory-startup -P blender/director.py -- scenes/<scene>.yaml out --fast --frames 24 --qa`
   then `uv run python -m slate_stage.qa.gates --image out/preview0001.png --scene scenes/<scene>.yaml`
   and the docs/QA.md vision prompt on `out/contact_sheet.png` + `out/blocking.png`.
3. **Run on a host:** `media-run run --target <host> --dir "$PWD" --sync <subdir> -- <argv...>`.
   `media-run exec` passes argv, not a shell string: put shell logic in a script file. On gaming add
   `--free-gpu` (pauses Bonsai llama-server and unloads Ollama, restores both afterwards; check VRAM is
   back to about 10 GiB used).
4. **Final renders:** split by shot (setup segment), never inside one shot; longest shots to gaming;
   about 60/40 gaming/mbp by measured fps. Encode with NVENC (gaming) or VideoToolbox (Macs); mux the
   aired/approved audio untouched.
5. **Benchmark a profile:** `media-run run --target <host> [--free-gpu] --dir "$PWD" --sync bench -- python bench/batch.py <host>`;
   commit only `bench/results/*.json` and downscaled `bench/qa/*.png`.
6. **Colab burst (only per PLAN §4 rule):** `colab run --gpu L4 --timeout 0 tools/colab_render.py`;
   log CU before/after; stop the VM in `finally`.
7. **Cues (skavenblight):** Rhubarb `-f json --extendedShapes GHX --dialogFile <turn text>` per turn;
   reuse youtube-pilot `audio/<ep>/scene_NN.words.json` instead of re-running Whisper; measure the audio
   lead (about 0.35 s in v2 scenes) instead of hard-coding it.

## Stage isolation and grading
- **One short-context card per stage.** Each stage (blocking, light/colour, materials, detail,
  polish) is its own card with a fresh session. The card body carries the inputs and the exit
  criterion; the worker does not inherit the previous stage's reasoning.
- **Per-stage QA artifacts** (docs/QA.md): `director.py --qa --off-axis` writes `probe.json`,
  `qa_clearance.json`, `blocking.png`, `off_axis_sheet.png`, `contact_sheet.png`. Run
  `probe_gates` on the probe (`python -m slate_stage.qa.probe_gates OUT/probe.json`), check
  `qa_clearance.json` (`clearance_check`, 0.45 m BVH rule), and read `off_axis_sheet.png` for
  floating or missing geometry. Build `pair_sheet.png` with
  `python -m slate_stage.qa.pair_sheet --left target.png --right render.png --out pair_sheet.png --score`.
- **Critic runs in a fresh context** (separate reviewer or `vision_analyze` turn, never the
  builder). Tiered 0-10 rubric, exit at `>= 8` on 3-of-3 reads, architectural reset when the
  score gains `< +1` over 2 consecutive rounds. Full text: docs/QA.md.
- **`ffmpeg`-only grading:** grade video stages with `ffmpeg`/`ffprobe` and the numeric gates
  (extract frames, `qa.ssim`, `qa.transitions`); do not add other media tools or model calls to
  a grading step. Vision is used only for the critic turn on the sheets above.
- **$0-first asset intake:** try local and existing assets first; paid generation is the last
  rung of `slate_stage.tools.asset_intake` and passes the `slate_stage.budget` gate
  (`budget.py`, ledger `budget/ledger.jsonl`) before spending. See docs/ASSET_INTAKE.md.

## Pitfalls learned in SS-KICK
- EEVEE factory defaults are slow and lossy: 64 TAA samples, shadow jitter on every light (EEVEE logs
  shadow-buffer overflow and may drop shadow detail), raytracing on, PNG writes inside the timed loop.
  Always render with a named profile from `blender/profiles.py` (lands in SS-SET1 ticket 1), never defaults.
- Headless EEVEE on Windows works over plain SSH (Vulkan context). No interactive scheduled task or WSL
  is needed; Cycles uses OptiX.
- Verify the device, do not trust the engine name: `bench_scene.build` raises unless EEVEE reports the
  RTX 3080 (Windows) or Metal/Apple (macOS). Keep that check in any new render entry point.
- Linux/Colab EEVEE: plain EGL silently fell back to Mesa llvmpipe. Use
  `xvfb-run -a -s '-screen 0 1920x1080x24'` with `__GLX_VENDOR_LIBRARY_NAME=nvidia`.
- Colab L4 and G4 returned HTTP 503 (capacity); the fallback T4 is slower than gaming and mbp for every
  profile. Session setup (tarball download + extract + clone) adds about 37 s of wall clock.
- macOS hosts need an active console login for Metal rendering; logged-out operation is untested.
  macOS process RSS is a high-water mark of system memory, not VRAM; Windows peak memory was not sampled.
- felix EEVEE is ~6x slower than mbp, more than the GPU core ratio suggests; re-measure before giving it
  finals.
- Rhubarb's official macOS build is x86_64 only: needs Rosetta 2 (`softwareupdate --install-rosetta
  --agree-to-license`); mbp lacked it.
- The director needs third-party Python (pydantic, yaml) inside Blender's interpreter: pass
  `--env SLATE_SITE_PACKAGES=<site-packages>` (see `tools/smoke_blender.sh`).
- Windows-written JSON has CRLF line endings; parse it, do not diff it byte-for-byte.
- gaming shell is PowerShell: separate commands with `;`, not `&&`. No winget there.
- mbp was upgraded 5.3.0 -> 5.3.1 via brew cask; the old app is kept at `/Applications/Blender-5.3.0.app.bak`.
- Kanban branch names come from card titles: a title with `..` (e.g. `SS-PERF..SS-SLICE`) produced an
  invalid git ref and failed worktree creation twice. Avoid `..` in card titles.
- Worker shells refuse inline `python -c`, heredocs and `rm -rf`: write probes to `$TMPDIR/*.py`.

## Review checklist (reviewer profile)
- No Blender/render commands targeting omarchy or skavenblight. squig only via the render queue or a
  run that holds its box-lease (`farm run --lease squig`, or a manual claim and release).
- New render code uses a named profile and verifies the device.
- No full-res art, frames or `.blend` files added to git.
- Files <= 400 LOC; `bpy` imports only under `blender/`.
- Numbers quoted in docs come from a committed `bench/results/*.json`.

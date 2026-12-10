# Headless render hosts

**No host reached the 1080p `eevee_full` target of 1 frame/s.** Gaming was closest at 0.65 frames/s. Stop tuning this baseline; choose a lower-resolution EEVEE trial, slower Cycles-only rendering, or a Godot spike before sizing production.

| Host (GPU / system RAM) | EEVEE fast (s/frame) | EEVEE full (s/frame) | Cycles 64 (s/frame) | Suggested use |
|---|---:|---:|---:|---|
| gaming (RTX 3080 12 GB VRAM) | 1.2448 | 1.5286 | 12.9502 | First choice for EEVEE |
| mbp (M4 Max / 36 GB) | 2.1708 | 2.3358 | 8.9231 | Fastest tested Cycles host |
| felix (M4 / 24 GB) | 13.0432 | 15.2106 | 21.3096 | Overflow, not primary renderer |

One 48-frame animation per cell, Blender 5.3.1, 1920×1080. Wall time includes PNG writes and first-frame render setup but excludes process launch, scene construction and encoding. No warm-up or best-of selection. The 5 s dolly plays at 48/5 fps; playback duration is not render speed. See [raw results](../bench/results/) and [six-frame sheets](../bench/qa/). macOS RSS is a process high-water mark (bytes), not dedicated VRAM. Windows peak memory was not sampled.

## Reproduce

From the worktree, run `~/lab/bin/media-run run --target mbp --dir "$PWD" --sync bench -- python bench/batch.py mbp`. Substitute `felix` at both positions for the other Mac. Both used `/Applications/Blender.app/Contents/MacOS/Blender` (Homebrew cask), EEVEE Metal and Cycles GPU Metal. Keep hosts awake; both had an active console login. Logged-out operation wasn't tested.

On Windows 11, `~/lab/bin/media-run run --target gaming --free-gpu --dir "$PWD" --sync bench -- python bench/batch.py gaming` **worked over plain SSH**. The portable binary is `%USERPROFILE%\tools\blender-5.3\blender.exe`. Blender reported the RTX 3080 through Vulkan for EEVEE and OptiX for Cycles. No interactive scheduled task was necessary or tested. `tools/hosts/gaming_run.ps1` wraps the same batch. `--free-gpu` paused Bonsai and unloaded Ollama; free-up left 44 MiB used. After restore, both llama-server processes were present and VRAM usage was back to about 10 GiB.

Frames and hardware-encoded MP4s (NVENC or VideoToolbox) stay in `bench/out/<host>/`; only the downscaled QA sheets, source thumbnails and JSON are versioned. For a clean rerun, use a fresh output directory. All three contact sheets showed intact silhouettes, visible haze and subtle light variation. EEVEE reported shadow-buffer overflow; missing shadow detail is possible even though the sheets showed no obvious clipping. These measurements describe this scene, not a guarantee for finished sets.
